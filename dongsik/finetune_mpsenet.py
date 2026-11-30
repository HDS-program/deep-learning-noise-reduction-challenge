"""한동식 2차 실험: MP-SENet(크기·위상 병렬 복원 + PESQ 판별기)을 Train 데이터로 미세조정.

- 모델: MP-SENet (Lu, Ai, Ling, Interspeech 2023, MIT License) — 원본 코드는 dongsik/mpsenet/ (SOURCE.md 참고)
- 출발점: 사전학습 가중치 g_best_dns(DNS Challenge) 또는 g_best_vb(VoiceBank+DEMAND)
- 손실: 원 논문 설정 그대로 — 압축 크기 L2(0.9) + 위상 anti-wrapping(0.3) + 복소수 L2(0.1)
        + STFT 일관성(0.1) + PESQ 판별기 metric(0.05) + 시간 L1(0.2)
  판별기는 매 스텝 실제 PESQ-WB를 맞히도록 함께 학습(MetricGAN 방식)
- 학습 데이터: 배포 Train(1,296쌍). --holdout으로 일부 잡음 종류를 학습에서 빼고 "처음 보는 잡음" 성능을 따로 확인 가능
- 평가: Validation 164개 전체(3초)에서 PESQ-WB, SNR. epoch마다 재서 가장 높은 가중치를 저장

사용 예 (Colab, GPU):
  python dongsik/finetune_mpsenet.py --data /content/drive/MyDrive/deep_learning_noise_reduction_challenge \
      --ckpt dongsik/mpsenet/best_ckpt/g_best_dns --out /content/drive/MyDrive/dongsik_runs/mpsenet_1 --minutes 40
  python dongsik/finetune_mpsenet.py ... --minutes 0      # 학습 없이 zero-shot 평가만
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mpsenet"))
from models.model import MPNet, phase_losses            # noqa: E402  (원본 MP-SENet 코드)
from models.discriminator import MetricDiscriminator   # noqa: E402
from pesq import pesq                                   # noqa: E402

SR = 16000


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def mag_pha_stft(y, h):
    """원본 dataset.mag_pha_stft와 같은 계산 (압축 크기, 위상, 압축 복소수)"""
    win = torch.hann_window(h.win_size, device=y.device)
    spec = torch.view_as_real(torch.stft(y, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=win,
                                         center=True, pad_mode="reflect", normalized=False, return_complex=True))
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    mag = torch.pow(mag, h.compress_factor)
    return mag, pha, torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)


def mag_pha_istft(mag, pha, h, length):
    mag = torch.pow(mag, 1.0 / h.compress_factor)
    win = torch.hann_window(h.win_size, device=mag.device)
    return torch.istft(torch.complex(mag * torch.cos(pha), mag * torch.sin(pha)), h.n_fft, hop_length=h.hop_size,
                       win_length=h.win_size, window=win, center=True, length=length)


def rms_norm(noisy):
    """원본과 같은 정규화: noisy의 RMS가 1이 되도록 하는 배수 [B, 1]"""
    return torch.sqrt(noisy.shape[1] / (noisy.pow(2).sum(1, keepdim=True) + 1e-12))


def enhance(model, noisy, h, shifts=(0,)):
    """noisy [B, T] (원래 크기) -> 복원 [B, T] (원래 크기로 되돌림).
    shifts: 시간 이동 평균(TTA). 입력 앞에 s샘플을 덧대 STFT 프레임 위치를 바꿔 처리한 뒤 되돌려 평균"""
    T = noisy.shape[1]
    outs = []
    for sft in shifts:
        x = F.pad(noisy, (sft, 0)) if sft else noisy
        k = rms_norm(x)
        mag, pha, _ = mag_pha_stft(x * k, h)
        mag_g, pha_g, _ = model(mag, pha)
        outs.append((mag_pha_istft(mag_g, pha_g, h, x.shape[1]) / k)[:, sft:sft + T])
    return torch.stack(outs).mean(0)


def load_split(root, split):
    df = pd.read_csv(root / split / "samples.csv", encoding="utf-8-sig")
    noisy = np.stack([sf.read(root / p, dtype="float32")[0] for p in df.noisy_path])
    clean = np.stack([sf.read(root / p, dtype="float32")[0] for p in df.clean_path])
    return df, noisy, clean


def safe_pesq(c, e):
    try:
        return pesq(SR, c, e, "wb")
    except Exception:
        return None


@torch.no_grad()
def evaluate(model, noisy, clean, h, device, batch=1, shifts=(0,)):
    model.eval()
    pesqs, snrs = [], []
    for i in range(0, len(noisy), batch):
        # 원본 MP-SENet은 어텐션이 (배치×주파수) 축을 순서로 보므로, 원본 추론처럼 파일 하나씩 처리
        est = enhance(model, torch.from_numpy(noisy[i:i + batch]).to(device), h, shifts).cpu().numpy().astype(np.float64)
        for c, e in zip(clean[i:i + batch].astype(np.float64), est):
            p = safe_pesq(c, e)
            pesqs.append(np.nan if p is None else p)
            snrs.append(10 * np.log10(np.sum(c ** 2) / max(np.sum((c - e) ** 2), 1e-12)))
    model.train()
    return np.array(pesqs), np.array(snrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True, help="사전학습 가중치 (예: dongsik/mpsenet/best_ckpt/g_best_dns)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=40.0, help="학습 시간 상한(분). 0이면 zero-shot 평가만")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2,
                    help="원본 어텐션이 배치 축까지 섞어 계산해 메모리가 배치 제곱으로 늘어남. T4 기준 2 권장")
    ap.add_argument("--segment", type=int, default=32000, help="학습 구간 길이(샘플), 원 논문 2초")
    ap.add_argument("--holdout", default="", help="학습에서 뺄 잡음 종류(쉼표 구분)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metric_w", type=float, default=0.05, help="PESQ 판별기(metric) 손실 비중. 원 논문 0.05")
    ap.add_argument("--tta", type=int, default=1, help="평가 시 시간 이동 평균 횟수 (hop을 이만큼 나눈 간격으로 이동)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h = AttrDict(json.loads((Path(args.ckpt).parent / "config.json").read_text()))
    shifts = tuple(round(k * h.hop_size / args.tta) for k in range(args.tta))

    print("데이터 읽는 중...", flush=True)
    tr_df, tr_noisy, tr_clean = load_split(root, "train")
    va_df, va_noisy, va_clean = load_split(root, "validation")
    holdout = [c.strip() for c in args.holdout.split(",") if c.strip()]
    if holdout:
        keep = ~tr_df.noise_category.isin(holdout).values
        tr_noisy, tr_clean = tr_noisy[keep], tr_clean[keep]
    held = va_df.noise_category.isin(holdout).values if holdout else np.zeros(len(va_df), bool)
    print(f"Train {len(tr_noisy)}쌍 (제외 잡음 {holdout or '없음'}) / Validation {len(va_noisy)}쌍 "
          f"(그중 제외 잡음 {int(held.sum())}개) / 장치 {device}", flush=True)

    model = MPNet(h).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["generator"])

    def report(tag, p, s):
        line = f"[{tag}] Validation PESQ {np.nanmean(p):.4f}  SNR {np.mean(s):.2f}"
        if held.any():
            line += f"  | 제외 잡음 PESQ {np.nanmean(p[held]):.4f}  나머지 PESQ {np.nanmean(p[~held]):.4f}"
        print(line, flush=True)

    p0, s0 = evaluate(model, va_noisy, va_clean, h, device, shifts=shifts)
    report("학습 전 zero-shot", p0, s0)
    result = {"ckpt": str(args.ckpt), "holdout": holdout, "lr": args.lr, "batch": args.batch,
              "metric_w": args.metric_w, "tta": args.tta,
              "segment": args.segment, "seed": args.seed, "train_pairs": int(len(tr_noisy)),
              "zero_shot": {"pesq_wb": round(float(np.nanmean(p0)), 4), "snr_db": round(float(np.mean(s0)), 2)},
              "epochs": []}
    best = (float(np.nanmean(p0)), 0, p0, s0)
    save_best = lambda: torch.save({"generator": model.state_dict()}, out / "g_finetuned")   # noqa: E731

    if args.minutes > 0:
        disc = MetricDiscriminator().to(device)
        opt_g = torch.optim.AdamW(model.parameters(), args.lr, betas=[h.adam_b1, h.adam_b2])
        opt_d = torch.optim.AdamW(disc.parameters(), args.lr, betas=[h.adam_b1, h.adam_b2])
        t0, step, epoch, stop = time.time(), 0, 0, False
        model.train(); disc.train()
        while not stop:
            epoch += 1
            order = np.random.permutation(len(tr_noisy))
            for i in range(0, len(order) - args.batch + 1, args.batch):
                idx = order[i:i + args.batch]
                st = [random.randint(0, tr_noisy.shape[1] - args.segment) for _ in idx]
                noisy = torch.from_numpy(np.stack([tr_noisy[j, s:s + args.segment] for j, s in zip(idx, st)])).to(device)
                clean = torch.from_numpy(np.stack([tr_clean[j, s:s + args.segment] for j, s in zip(idx, st)])).to(device)
                k = rms_norm(noisy); noisy, clean = noisy * k, clean * k          # 원본과 같은 정규화
                one = torch.ones(len(idx), device=device)

                c_mag, c_pha, c_com = mag_pha_stft(clean, h)
                n_mag, n_pha, _ = mag_pha_stft(noisy, h)
                mag_g, pha_g, com_g = model(n_mag, n_pha)
                audio_g = mag_pha_istft(mag_g, pha_g, h, args.segment)
                mag_hat, _, com_hat = mag_pha_stft(audio_g, h)

                # 판별기: 실제 PESQ-WB(0~1로 정규화)를 맞히도록 학습
                scores = [safe_pesq(c, g) for c, g in zip(clean.detach().cpu().numpy().astype(np.float64),
                                                          audio_g.detach().cpu().numpy().astype(np.float64))]
                opt_d.zero_grad()
                loss_d = F.mse_loss(disc(c_mag, c_mag).flatten(), one)
                if all(s is not None for s in scores):
                    target = torch.tensor([(s - 1) / 3.5 for s in scores], device=device, dtype=torch.float32)
                    loss_d = loss_d + F.mse_loss(disc(c_mag, mag_hat.detach()).flatten(), target)
                loss_d.backward(); opt_d.step()

                # 생성기: 원 논문과 같은 가중합
                opt_g.zero_grad()
                ip, gd, iaf = phase_losses(c_pha, pha_g)
                loss_g = (F.mse_loss(c_mag, mag_g) * 0.9 + (ip + gd + iaf) * 0.3
                          + F.mse_loss(c_com, com_g) * 2 * 0.1 + F.mse_loss(com_g, com_hat) * 2 * 0.1
                          + F.mse_loss(disc(c_mag, mag_hat).flatten(), one) * args.metric_w
                          + F.l1_loss(clean, audio_g) * 0.2)
                if not torch.isfinite(loss_g):
                    continue
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt_g.step()
                step += 1
                if step % 100 == 0:
                    ok = [s for s in scores if s is not None]
                    print(f"  epoch {epoch} step {step}  생성기 손실 {loss_g.item():.3f}  "
                          f"학습 구간 PESQ {np.mean(ok) if ok else float('nan'):.3f}  ({(time.time() - t0) / 60:.1f}분)", flush=True)
                if time.time() - t0 > args.minutes * 60:
                    stop = True
                    break

            p, s = evaluate(model, va_noisy, va_clean, h, device, shifts=shifts)
            report(f"epoch {epoch} ({step}스텝, {(time.time() - t0) / 60:.1f}분)", p, s)
            result["epochs"].append({"epoch": epoch, "steps": step, "pesq_wb": round(float(np.nanmean(p)), 4),
                                     "snr_db": round(float(np.mean(s)), 2)})
            if np.nanmean(p) > best[0]:
                best = (float(np.nanmean(p)), epoch, p, s)
                save_best()
                print(f"  → 최고 기록, 가중치 저장 ({out / 'g_finetuned'})", flush=True)

    if best[1] == 0:
        save_best()      # 학습이 오히려 낮으면 사전학습 가중치 그대로 저장
    (out / "config.json").write_text(json.dumps(h, indent=4), encoding="utf-8")
    _, bp, bs = best[1], best[2], best[3]
    result["best"] = {"epoch": best[1], "pesq_wb": round(float(np.nanmean(bp)), 4), "snr_db": round(float(np.mean(bs)), 2)}
    if held.any():
        result["best"]["holdout_pesq"] = round(float(np.nanmean(bp[held])), 4)
        result["zero_shot"]["holdout_pesq"] = round(float(np.nanmean(p0[held])), 4)
    per = pd.DataFrame({"segment_id": va_df.segment_id, "noise_category": va_df.noise_category,
                        "pesq_zero_shot": p0, "pesq_best": bp, "snr_best": bs})
    per.to_csv(out / "validation_per_file.csv", index=False, encoding="utf-8-sig")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
