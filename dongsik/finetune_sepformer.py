"""한동식 2차 1회차 실험: 사전학습 SepFormer(DNS4, 16 kHz)를 Train 1,296쌍으로 미세조정.

- 출발점: SpeechBrain sepformer-dns4-16k-enhancement (Apache-2.0), 저장소 pretrained/ 폴더의 가중치를 그대로 사용
- 손실: SI-SNR (출력 크기와 무관한 파형 손실, SepFormer 원래 학습 손실과 같음)
- 평가: 출력을 입력 파형 방향으로 최소제곱 투영(y * <x,y>/<y,y>)해 크기·부호를 맞춘 뒤 PESQ-WB, SNR 계산
  (투영은 noisy 입력만 사용하므로 테스트 시 clean을 쓰지 않음)
- 학습 전(zero-shot)과 학습 후를 같은 Validation 164개로 비교

사용 예 (Colab):
  python dongsik/finetune_sepformer.py --data /content/drive/MyDrive/deep_learning_noise_reduction_challenge \
      --sepformer pretrained/sepformer-dns4-16k --out /content/drive/MyDrive/dongsik_runs --minutes 12
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from pesq import pesq


def load_sepformer(model_dir, device):
    from speechbrain.inference.separation import SepformerSeparation
    kwargs = dict(source=str(model_dir), savedir=str(model_dir), run_opts={"device": device})
    try:
        from speechbrain.utils.fetching import LocalStrategy
        return SepformerSeparation.from_hparams(**kwargs, local_strategy=LocalStrategy.NO_LINK)
    except (ImportError, TypeError):
        return SepformerSeparation.from_hparams(**kwargs)


def forward(mods, mix):
    """SepFormer 순전파 (separate_batch와 같은 계산, 학습용으로 기울기 유지). mix: [B, T] -> [B, T]"""
    w = mods.encoder(mix)                 # [B, N, L]
    mask = mods.masknet(w)                # [S, B, N, L], DNS4 향상 모델은 S=1
    est = mods.decoder(w * mask[0])       # [B, T']
    T = mix.shape[1]
    if est.shape[1] < T:
        est = F.pad(est, (0, T - est.shape[1]))
    return est[:, :T]


def neg_si_snr(est, ref, eps=1e-8):
    est = est - est.mean(dim=1, keepdim=True)
    ref = ref - ref.mean(dim=1, keepdim=True)
    target = (est * ref).sum(1, keepdim=True) / (ref.pow(2).sum(1, keepdim=True) + eps) * ref
    noise = est - target
    return -(10 * torch.log10(target.pow(2).sum(1) / (noise.pow(2).sum(1) + eps) + eps)).mean()


def project(y, x):
    """출력 y를 입력 x 방향으로 최소제곱 투영: 크기와 부호를 입력에 맞춤 (clean 사용 안 함)"""
    return y * (np.dot(x, y) / max(np.dot(y, y), 1e-12))


def load_pairs(root, split):
    df = pd.read_csv(root / split / "samples.csv", encoding="utf-8-sig")
    noisy = np.stack([sf.read(root / p, dtype="float32")[0] for p in df.noisy_path])
    clean = np.stack([sf.read(root / p, dtype="float32")[0] for p in df.clean_path])
    return df, noisy, clean


@torch.no_grad()
def evaluate(mods, noisy, clean, device, batch=8):
    mods.eval()
    pesqs, snrs = [], []
    for i in range(0, len(noisy), batch):
        est = forward(mods, torch.from_numpy(noisy[i:i + batch]).to(device)).float().cpu().numpy()
        for x, c, y in zip(noisy[i:i + batch], clean[i:i + batch], est):
            y = project(y.astype(np.float64), x.astype(np.float64))
            pesqs.append(pesq(16000, c, y, "wb"))
            snrs.append(10 * np.log10(np.sum(c ** 2) / max(np.sum((c - y) ** 2), 1e-12)))
    return float(np.mean(pesqs)), float(np.mean(snrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sepformer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=12.0, help="학습 시간 상한(분)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("데이터 읽는 중...", flush=True)
    _, tr_noisy, tr_clean = load_pairs(root, "train")
    _, va_noisy, va_clean = load_pairs(root, "validation")
    print(f"Train {len(tr_noisy)}쌍 / Validation {len(va_noisy)}쌍 / 장치 {device}", flush=True)

    sep = load_sepformer(args.sepformer, device)
    mods = sep.mods

    zs = evaluate(mods, va_noisy, va_clean, device)
    print(f"[학습 전 zero-shot] Validation PESQ {zs[0]:.4f}  SNR {zs[1]:.2f}", flush=True)

    params = [p for p in mods.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.startswith("cuda")))
    t0, step, epoch, losses = time.time(), 0, 0, []
    done = False
    while not done:
        epoch += 1
        mods.train()
        order = np.random.permutation(len(tr_noisy))
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            mix = torch.from_numpy(tr_noisy[idx]).to(device)
            ref = torch.from_numpy(tr_clean[idx]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.startswith("cuda"))):
                est = forward(mods, mix)
            loss = neg_si_snr(est.float(), ref)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item()); step += 1
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}  최근 100스텝 SI-SNR {-np.mean(losses[-100:]):.2f} dB  "
                      f"({(time.time() - t0) / 60:.1f}분)", flush=True)
            if time.time() - t0 > args.minutes * 60:
                done = True
                break

    ft = evaluate(mods, va_noisy, va_clean, device)
    minutes = (time.time() - t0) / 60
    print(f"[미세조정 후] Validation PESQ {ft[0]:.4f}  SNR {ft[1]:.2f}  "
          f"(zero-shot 대비 PESQ {ft[0] - zs[0]:+.4f}, {step}스텝, {epoch}epoch, {minutes:.1f}분)", flush=True)

    torch.save({k: v.state_dict() for k, v in mods.items()}, out / "sepformer_dns4_finetuned.pt")
    result = {
        "experiment": "SepFormer DNS4 fine-tuning on Train (SI-SNR)",
        "train_pairs": int(len(tr_noisy)), "validation_pairs": int(len(va_noisy)),
        "lr": args.lr, "batch": args.batch, "seed": args.seed, "steps": step, "epochs_started": epoch,
        "train_minutes": round(minutes, 1),
        "zero_shot": {"pesq_wb": round(zs[0], 4), "snr_db": round(zs[1], 2)},
        "finetuned": {"pesq_wb": round(ft[0], 4), "snr_db": round(ft[1], 2)},
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
