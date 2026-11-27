"""10조 신호등 · 2차 챌린지 추론 코드

구성 (--mode)
- B (기본): 사전학습 모델 앙상블 + 약한 고역 선반 필터
- A: 사전학습 모델 앙상블만

input/ 의 모든 WAV를 읽어 잡음을 제거하고 output/ 바로 아래에 같은 파일명으로 저장합니다.

처리 과정 (입력 noisy만 사용, 정답 음성은 쓰지 않음)
1. 사전학습 딥러닝 모델 4개로 각각 잡음 제거
   - MossFormerGAN_SE_16K (ClearerVoice-Studio): 원래 입력 + 부호를 뒤집은 입력, 두 결과 평균(테스트 시 증강)
   - FRCRN_SE_16K (ClearerVoice-Studio)
   - MossFormer2_SE_48K (ClearerVoice-Studio): 16 kHz → 48 kHz로 바꿔 처리 후 16 kHz로 되돌림
   - SepFormer DNS4 (SpeechBrain, speechbrain/sepformer-dns4-16k-enhancement)
2. 각 출력을 입력 파형 방향으로 최소제곱 투영 → 크기·부호 보정
3. 가중 평균 0.65 / 0.10 / 0.20 / 0.05 (Train 데이터로 정함) 후 다시 투영
4. (구성 B) 고역 선반 필터: 2.5 kHz 이하 0 dB → 3.5 kHz 이상 -10 dB (FIR 513탭, 위상 지연 없음)
5. 입력과 같은 표본률·채널 수·표본 수·WAV 형식으로 저장

모든 가중치는 저장소의 checkpoints/, pretrained/ 에 포함되어 있으며 실행 중 다운로드하지 않습니다.
실행: python denoise.py   (기본 input/ → output/)
      python denoise.py --input 경로 --output 경로 --device cpu --mode B
"""
import argparse
import os
import shutil
import tempfile
from math import gcd
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # 추론 중 다운로드 금지
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
import torch
from scipy import signal

ROOT = Path(__file__).resolve().parent
SEPFORMER_DIR = ROOT / "pretrained" / "sepformer-dns4-16k"
SR = 16000
MIN_LEN = 1600
WEIGHTS = {"moss": 0.65, "frcrn": 0.10, "m2_48k": 0.20, "sepformer": 0.05}
EQ_FREQS, EQ_GAINS_DB = (2500.0, 3500.0), (0.0, -10.0)


def project(x, y):
    """y를 x 방향으로 최소제곱 투영 (크기와 부호 보정)."""
    e = float(np.dot(y, y))
    if not np.isfinite(e) or e <= 1e-20:
        return np.zeros_like(x)
    return y * (float(np.dot(x, y)) / e)


def fix_len(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.reshape(-1, y.shape[-1])[0] if y.shape[-1] > y.shape[0] else y[:, 0]
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def shelf_eq(x):
    g = 10 ** (np.asarray(EQ_GAINS_DB) / 20)
    h = signal.firwin2(513, np.r_[0, EQ_FREQS, SR / 2] / (SR / 2), np.r_[g[0], g, g[-1]])
    return signal.fftconvolve(x, h, mode="same")


def run_clearvoice(model_name, waves, rate, work):
    """ClearVoice 파일 입출력 방식(검증에 쓴 방식과 동일)으로 여러 파형을 한 번에 처리."""
    from clearvoice import ClearVoice
    in_dir, out_dir = work / f"in_{model_name}_{rate}", work / f"out_{model_name}_{rate}"
    in_dir.mkdir(parents=True, exist_ok=True)
    names = [f"{i:06d}.wav" for i in range(len(waves))]
    for n, w in zip(names, waves):
        sf.write(str(in_dir / n), w.astype(np.float32), rate, subtype="FLOAT")
    cwd = os.getcwd()
    os.chdir(ROOT)  # ClearVoice는 checkpoints/<모델명>/ 을 현재 폴더 기준으로 찾음
    try:
        cv = ClearVoice(task="speech_enhancement", model_names=[model_name])
        cv(input_path=str(in_dir), online_write=True, output_path=str(out_dir))
    finally:
        os.chdir(cwd)
    found = {p.name: p for p in out_dir.rglob("*.wav")}
    return [sf.read(str(found[n]))[0] for n in names]


def load_sepformer(device):
    from speechbrain.inference.separation import SepformerSeparation
    kwargs = dict(source=str(SEPFORMER_DIR), savedir=str(SEPFORMER_DIR), run_opts={"device": device})
    try:
        from speechbrain.utils.fetching import LocalStrategy
        model = SepformerSeparation.from_hparams(**kwargs, local_strategy=LocalStrategy.NO_LINK)
    except (ImportError, TypeError):
        model = SepformerSeparation.from_hparams(**kwargs)
    model.eval()
    return model


def enhance_batch(waves, device, mode="B", work=None):
    """waves: 16 kHz 한 채널 파형(float64) 목록 → 같은 길이의 복원 파형 목록."""
    lens = [len(w) for w in waves]
    padded = [np.pad(w, (0, max(0, MIN_LEN - len(w)))) for w in waves]
    outs = {}
    outs["moss"] = run_clearvoice("MossFormerGAN_SE_16K", padded, SR, work)
    outs["moss_neg"] = run_clearvoice("MossFormerGAN_SE_16K", [-w for w in padded], SR, work)
    outs["frcrn"] = run_clearvoice("FRCRN_SE_16K", padded, SR, work)
    up48 = [signal.resample_poly(w, 3, 1) for w in padded]
    outs["m2_48k"] = [signal.resample_poly(np.asarray(y, dtype=np.float64), 1, 3)
                      for y in run_clearvoice("MossFormer2_SE_48K", up48, 48000, work)]
    sep = load_sepformer(device)
    with torch.inference_mode():
        outs["sepformer"] = [sep.separate_batch(torch.from_numpy(w.astype(np.float32))[None].to(device))[0, :, 0].cpu().numpy()
                             for w in padded]
    del sep

    results = []
    for i, w in enumerate(padded):
        n = len(w)
        if not np.any(w):
            results.append(np.zeros(lens[i])); continue
        p = {k: project(w, fix_len(v[i], n)) for k, v in outs.items()}
        moss = (p["moss"] + p["moss_neg"]) / 2
        e = (WEIGHTS["moss"] * moss + WEIGHTS["frcrn"] * p["frcrn"]
             + WEIGHTS["m2_48k"] * p["m2_48k"] + WEIGHTS["sepformer"] * p["sepformer"])
        e = project(w, e)
        if mode == "B":
            e = shelf_eq(e)
        results.append(np.nan_to_num(e)[:lens[i]])
    return results


def main():
    parser = argparse.ArgumentParser(description="10조 신호등 2차 챌린지 잡음 제거")
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="output")
    parser.add_argument("--device", default=None, help="cuda:0 또는 cpu (기본: GPU가 있으면 GPU)")
    parser.add_argument("--mode", default="B", choices=["A", "B"], help="B: 고역 필터(기본), A: 앙상블만")
    args = parser.parse_args()

    resolve = lambda t: Path(t).resolve() if (Path(t).is_absolute() or Path(t).exists()) else (ROOT / t).resolve()
    in_dir, out_dir = resolve(args.input), resolve(args.output)
    if not in_dir.is_dir():
        raise SystemExit(f"입력 폴더가 없습니다: {in_dir}")
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"입력 {in_dir} ({len(files)}개) → 출력 {out_dir} | 장치 {device} | 구성 {args.mode}", flush=True)

    # 모든 파일의 모든 채널을 16 kHz 파형으로 모아 한 번에 처리
    infos, waves, index = [], [], []
    for f in files:
        info = sf.info(str(f))
        data, rate = sf.read(str(f), dtype="float64", always_2d=True)
        infos.append((f, info, data.shape, rate))
        for ch in range(data.shape[1]):
            x = data[:, ch]
            if rate != SR and len(x):
                g = gcd(int(rate), SR)
                x = signal.resample_poly(x, SR // g, int(rate) // g)
            index.append((len(infos) - 1, ch, len(data)))
            waves.append(x)

    work = Path(tempfile.mkdtemp(prefix="denoise_"))
    try:
        enhanced = enhance_batch(waves, device, mode=args.mode, work=work) if waves else []
    finally:
        shutil.rmtree(work, ignore_errors=True)

    outs = [np.zeros(shape) for (_, _, shape, _) in infos]
    for (fi, ch, n), y in zip(index, enhanced):
        rate = infos[fi][3]
        if rate != SR and n:
            g = gcd(int(rate), SR)
            y = signal.resample_poly(y, int(rate) // g, SR // g)
        outs[fi][:, ch] = np.pad(y, (0, max(0, n - len(y))))[:n]
    for (f, info, _, rate), out in zip(infos, outs):
        peak = float(np.abs(out).max()) if out.size else 0.0
        if peak > 0.999:
            out = out * (0.999 / peak)
        subtype = info.subtype if sf.check_format("WAV", info.subtype) else "PCM_16"
        sf.write(str(out_dir / f.name), out, rate, subtype=subtype, format="WAV")
    print(f"{len(files)}개 저장 완료", flush=True)


if __name__ == "__main__":
    main()
