"""10조 신호등 — 2차 챌린지 제출 코드 (한동식 버전)

MP-SENet(크기·위상 병렬 복원) 두 가중치의 출력을 평균하는 체크포인트 앙상블 + 시간 이동 평균(TTA 8번).
  - 가중치 A: 공개 사전학습 가중치(DNS Challenge 데이터로 학습, 추가 학습 없음)
  - 가중치 B: A를 배포 Train 1,296쌍으로 미세조정한 가중치
각 가중치마다 입력을 STFT hop(100샘플)의 1/8씩 앞으로 밀어 8번 처리하고 되돌려 평균한 뒤, 두 가중치의 결과를 평균한다.

실행: python denoise.py              (기본: 이 파일 옆의 input/ → output/)
      python denoise.py --input <입력 폴더> --output <출력 폴더>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "dongsik" / "mpsenet"))
from models.model import MPNet   # noqa: E402  (MP-SENet 원본 코드, MIT License)

CHECKPOINTS = [
    BASE / "dongsik" / "mpsenet" / "best_ckpt" / "g_best_dns",   # A: 사전학습(DNS)
    BASE / "weights" / "mpsenet_ft2" / "g_finetuned",            # B: Train 미세조정
]
TTA = 8          # 시간 이동 평균 횟수
SR = 16000       # 모델 샘플링 주파수


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def mag_pha_stft(y, h):
    win = torch.hann_window(h.win_size, device=y.device)
    spec = torch.view_as_real(torch.stft(y, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=win,
                                         center=True, pad_mode="reflect", normalized=False, return_complex=True))
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    return torch.pow(mag, h.compress_factor), pha


def mag_pha_istft(mag, pha, h, length):
    mag = torch.pow(mag, 1.0 / h.compress_factor)
    win = torch.hann_window(h.win_size, device=mag.device)
    return torch.istft(torch.complex(mag * torch.cos(pha), mag * torch.sin(pha)), h.n_fft, hop_length=h.hop_size,
                       win_length=h.win_size, window=win, center=True, length=length)


@torch.no_grad()
def enhance_one(model, h, x, shifts):
    """x: [1, T] 원래 크기 -> [1, T]. 입력 RMS를 1로 맞춰 처리하고 되돌림 (원본 MP-SENet 추론과 같음)"""
    T = x.shape[1]
    outs = []
    for s in shifts:
        xs = F.pad(x, (s, 0)) if s else x
        k = torch.sqrt(xs.shape[1] / (xs.pow(2).sum(1, keepdim=True) + 1e-12))
        mag, pha = mag_pha_stft(xs * k, h)
        mag_g, pha_g, _ = model(mag, pha)
        outs.append((mag_pha_istft(mag_g, pha_g, h, xs.shape[1]) / k)[:, s:s + T])
    return torch.stack(outs).mean(0)


def load_models(device):
    models = []
    for ck in CHECKPOINTS:
        h = AttrDict(json.loads((ck.parent / "config.json").read_text()))
        m = MPNet(h).to(device)
        m.load_state_dict(torch.load(ck, map_location=device)["generator"])
        m.eval()
        models.append((m, h, [round(i * h.hop_size / TTA) for i in range(TTA)]))
    return models


def denoise_signal(x, fs, models, device):
    """x: 1차원 float 파형 -> 같은 길이의 복원 파형"""
    if len(x) == 0 or not np.any(x):
        return x.copy()
    if fs != SR:   # 평가 입력은 16 kHz지만, 다른 경우를 대비해 16 kHz로 바꿔 처리 후 되돌림
        from scipy.signal import resample_poly
        y16 = denoise_signal(resample_poly(x, SR, fs), SR, models, device)
        return np.pad(resample_poly(y16, fs, SR), (0, len(x)))[:len(x)]
    t = torch.from_numpy(np.asarray(x, dtype=np.float32))[None].to(device)
    if t.shape[1] < 512:   # STFT 창(400)보다 짧은 입력은 덧대서 처리
        t = F.pad(t, (0, 512 - t.shape[1]))
    y = torch.stack([enhance_one(m, h, t, sh) for m, h, sh in models]).mean(0)
    return y[0, :len(x)].cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(BASE / "input"))
    ap.add_argument("--output", default=str(BASE / "output"))
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_models(device)
    files = [p for p in sorted(in_dir.iterdir()) if p.is_file() and p.suffix.lower() == ".wav"]
    print(f"장치 {device}, 입력 {len(files)}개", flush=True)
    for n, path in enumerate(files, 1):
        info = sf.info(str(path))
        x, fs = sf.read(str(path), dtype="float64", always_2d=True)
        y = np.stack([denoise_signal(x[:, c], fs, models, device) for c in range(x.shape[1])], axis=1)
        if info.subtype.startswith("PCM"):
            y = np.clip(y, -1.0, 1.0)
        sf.write(str(out_dir / path.name), y[:, 0] if y.shape[1] == 1 else y, fs, subtype=info.subtype)
        if n % 50 == 0 or n == len(files):
            print(f"[{n}/{len(files)}] {path.name}", flush=True)
    print(f"{len(files)}개 저장 완료")


if __name__ == "__main__":
    main()
