"""10조 신호등 · 2차 챌린지 추론 코드 (구성 C9: 사전학습 모델 5개 앙상블 + 직접 학습한 보정 신경망 6개)

input/ 의 모든 WAV를 읽어 잡음을 제거하고 output/ 바로 아래에 같은 파일명으로 저장합니다.

처리 과정 (입력 noisy만 사용, 정답 음성은 쓰지 않음)
1. 사전학습 딥러닝 모델 5개로 각각 잡음 제거
   - MossFormerGAN_SE_16K (ClearerVoice-Studio): 원래 입력 + 부호를 뒤집은 입력, 두 결과 평균
   - FRCRN_SE_16K (ClearerVoice-Studio)
   - MossFormer2_SE_48K (ClearerVoice-Studio): 16 kHz → 48 kHz로 바꿔 처리 후 16 kHz로 되돌림
   - SepFormer DNS4 (SpeechBrain)
   - MP-SENet 공식 DNS 가중치 (Lu 외, Interspeech 2023, MIT): 입력 RMS를 1로 맞춰 처리 후 되돌림
2. 각 출력을 입력 파형 방향으로 최소제곱 투영 → 크기·부호 보정
3. 앙상블
   - 4개 앙상블: 0.65 / 0.10 / 0.05 / 0.20 (MossFormerGAN / FRCRN / SepFormer / MossFormer2) 가중 평균 후 투영
   - 5개 앙상블: 4개 앙상블과 MP-SENet을 0.5 : 0.5로 섞고 투영 (비율은 Train으로 정함)
4. 보정 신경망(우리가 Train + 늘린 데이터로 학습, PESQ 손실): noisy·모델 출력·앙상블의 로그 크기 스펙트로그램
   (STFT 512/128, Hann)과 파일 평균 스펙트럼 → 2D CNN → 칸별 이득(0~2)을 앙상블 스펙트럼에 곱함
   - 입력 7채널 신경망 postnet_g1~g6(모델 5개 + 5개 앙상블, 64채널 CNN 뒤에 시간 축·주파수 축 양방향 GRU) 6개의 출력을
     평균하고 마지막에 다시 투영
   - (입력 6채널 신경망 postnet_v2* 를 weights/에 넣으면 GROUP7_WEIGHT 비율로 섞을 수 있으나 C6에서는 쓰지 않음)
5. 입력과 같은 표본률·채널 수·표본 수·WAV 형식으로 저장

모든 가중치는 저장소의 checkpoints/, pretrained/, mpsenet/best_ckpt/, weights/ 에 포함되어 있으며 실행 중 다운로드하지 않습니다.
실행: python denoise.py   (기본 input/ → output/)
      python denoise.py --input 경로 --output 경로 --device cpu
"""
import argparse
import json
import os
import sys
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
POSTNET_DIR = ROOT / "weights"
MPSENET_DIR = ROOT / "mpsenet"          # MP-SENet 원본 코드(MIT) + 공식 DNS 가중치
MP_RATIO = 0.5                          # 5개 앙상블에서 MP-SENet 비율 (Train 300개로 정함)
GROUP7_WEIGHT = 1.0                     # 12/4 C6: weights/에 7채널(64채널) v8·v9·v10·v11만 둠 → 6채널 그룹 없음. 6채널 파일이 남아 있어도 쓰지 않음 (실행 15번: Validation 3.9090 / DEMAND 3.6367)
SR = 16000
MIN_LEN = 1600
WEIGHTS = {"moss": 0.65, "frcrn": 0.10, "sepformer": 0.05, "m2_48k": 0.20}
NFFT, HOP = 512, 128
GRU_WEIGHT = 1.0                        # C9: weights/에 GRU 신경망 postnet_g1~g6만 둠 (실행 19번: Validation 3.9607 / DEMAND 3.6944). CNN만인 신경망이 함께 있으면 이 비율로 섞음


class PostNet(torch.nn.Module):
    """보정 신경망: (noisy, 모델 K개, 앙상블)의 로그 크기 cin=K+2채널 + 파일 평균 cin채널 + 주파수 위치 → 이득 0~2.
    axis=None: 2D CNN만 (postnet_v2~v11) / "t": CNN 뒤에 시간 축 양방향 GRU를 잔차로 더함 /
    "tf": 시간 축 GRU 뒤에 주파수 축 양방향 GRU를 한 번 더 (postnet_g*). axis는 가중치 이름(rnn, rnn2)에서 읽음."""
    def __init__(self, cin=6, ch=40, dils=((1, 1), (2, 1), (4, 2), (8, 4), (16, 8), (1, 1), (2, 2)), axis=None, blocks=1, hid=None):
        super().__init__()
        nn = torch.nn
        self.fpos = nn.Parameter(torch.zeros(1, 1, NFFT // 2 + 1, 1))
        layers, c = [], 2 * cin + 1
        for dt, df in dils:   # (시간 방향 팽창, 주파수 방향 팽창)
            layers += [nn.Conv2d(c, ch, 3, padding=(df, dt), dilation=(df, dt)), nn.PReLU(ch)]
            c = ch
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(ch, 1, 1)
        self.axis, self.blocks = axis, blocks
        hid = hid or ch // 2   # GRU 은닉 크기(방향마다). 2·hid가 ch와 다르면 Linear로 ch에 맞춰 더함
        gru = lambda: nn.GRU(ch, hid, batch_first=True, bidirectional=True)
        lin = lambda: nn.Linear(2 * hid, ch) if 2 * hid != ch else nn.Identity()
        if axis in ("t", "tf"):
            self.norm, self.rnn, self.proj = nn.LayerNorm(ch), gru(), lin()
        if axis == "tf":
            self.norm2, self.rnn2, self.proj2 = nn.LayerNorm(ch), gru(), lin()
        if axis == "tf" and blocks == 2:   # 시간 → 주파수 묶음을 한 번 더
            self.norm3, self.rnn3, self.proj3 = nn.LayerNorm(ch), gru(), lin()
            self.norm4, self.rnn4, self.proj4 = nn.LayerNorm(ch), gru(), lin()

    @staticmethod
    def _time(h, norm, rnn, proj):
        """주파수 칸마다 시간 축으로 양방향 GRU"""
        B, C, Fq, T = h.shape
        r, _ = rnn(norm(h.permute(0, 2, 3, 1).reshape(B * Fq, T, C)))
        return proj(r).reshape(B, Fq, T, C).permute(0, 3, 1, 2)

    @staticmethod
    def _freq(h, norm, rnn, proj):
        """프레임마다 주파수 축으로 양방향 GRU"""
        B, C, Fq, T = h.shape
        r, _ = rnn(norm(h.permute(0, 3, 2, 1).reshape(B * T, Fq, C)))
        return proj(r).reshape(B, T, Fq, C).permute(0, 3, 2, 1)

    def forward(self, F):
        g = F.mean(-1, keepdim=True).expand_as(F)
        pos = self.fpos.expand(F.shape[0], 1, F.shape[2], F.shape[3])
        h = self.body(torch.cat([F, g, pos], 1))
        if self.axis in ("t", "tf"):
            h = h + self._time(h, self.norm, self.rnn, self.proj)
        if self.axis == "tf":
            h = h + self._freq(h, self.norm2, self.rnn2, self.proj2)
            if self.blocks == 2:
                h = h + self._time(h, self.norm3, self.rnn3, self.proj3)
                h = h + self._freq(h, self.norm4, self.rnn4, self.proj4)
        return 2 * torch.sigmoid(self.head(h))[:, 0]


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


@torch.inference_mode()
def apply_postnets(nets, device, noisy, models, ens):
    """noisy, ens: [T], models: [K, T] → 보정된 파형 [T] (여러 신경망 각각 투영 후 평균).
    K=4: moss, frcrn, sepformer, m2_48k 순서 / K=5: 여기에 mpsenet 추가"""
    win = torch.hann_window(NFFT, device=device)
    stft = lambda x: torch.stft(x, NFFT, HOP, window=win, return_complex=True)
    nz = torch.from_numpy(noisy.astype(np.float32)).to(device)[None]
    rms = nz.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8
    md = torch.from_numpy(models.astype(np.float32)).to(device)[None] / rms[:, None]
    en = torch.from_numpy(ens.astype(np.float32)).to(device)[None] / rms
    ZE = stft(en)
    feats = [stft(nz / rms).abs()] + [stft(md[:, k]).abs() for k in range(md.shape[1])] + [ZE.abs()]
    F = torch.log(torch.stack(feats, 1) + 1e-4)
    outs = [project(noisy, (torch.istft(net(F) * ZE, NFFT, HOP, window=win, length=nz.shape[-1]) * rms)[0].double().cpu().numpy())
            for net in nets]
    return np.mean(outs, 0)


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


def run_mpsenet(waves, device):
    """MP-SENet 공식 DNS 가중치. 입력 RMS를 1로 맞춰 처리하고 되돌림 (원본 추론 방식과 같음, 시간 이동 평균 없음)."""
    # MP-SENet 원본 코드는 models, utils 라는 흔한 이름을 써서, 다른 패키지와 겹치지 않게 불러온 뒤 경로와 이름을 원래대로 돌려 둠
    names = ("models", "models.model", "models.transformer", "utils")
    saved = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(MPSENET_DIR))
    try:
        from models.model import MPNet
    finally:
        sys.path.remove(str(MPSENET_DIR))
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    ckpt = MPSENET_DIR / "best_ckpt" / "g_best_dns"
    h = AttrDict(json.loads((ckpt.parent / "config.json").read_text()))
    model = MPNet(h).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["generator"])
    model.eval()
    win = torch.hann_window(h.win_size, device=device)
    outs = []
    with torch.inference_mode():
        for w in waves:
            x = torch.from_numpy(np.asarray(w, dtype=np.float32))[None].to(device)
            k = torch.sqrt(x.shape[1] / (x.pow(2).sum(1, keepdim=True) + 1e-12))
            spec = torch.view_as_real(torch.stft(x * k, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=win,
                                                 center=True, pad_mode="reflect", normalized=False, return_complex=True))
            mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
            pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
            mag_g, pha_g, _ = model(torch.pow(mag, h.compress_factor), pha)
            mag_g = torch.pow(mag_g, 1.0 / h.compress_factor)
            y = torch.istft(torch.complex(mag_g * torch.cos(pha_g), mag_g * torch.sin(pha_g)), h.n_fft,
                            hop_length=h.hop_size, win_length=h.win_size, window=win, center=True, length=x.shape[1])
            outs.append((y / k)[0].double().cpu().numpy())
    del model
    return outs


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def load_postnets(device):
    """weights/postnet_*.pt 를 묶어서 불러옴. 입력 채널 수(cin)·채널 수(ch)는 첫 층 가중치 모양에서, GRU 여부(axis)는 가중치 이름에서 읽음.
    묶음 키: 6 (모델 4개 입력), 7 (모델 5개 입력, CNN만), "7g" (모델 5개 입력, GRU 포함)"""
    groups = {}
    for path in sorted(POSTNET_DIR.glob("postnet_*.pt")):
        state = torch.load(path, map_location=device, weights_only=True)
        cin = (state["body.0.weight"].shape[1] - 1) // 2
        ch = state["body.0.weight"].shape[0]
        axis = "tf" if "rnn2.weight_ih_l0" in state else ("t" if "rnn.weight_ih_l0" in state else None)
        blocks = 2 if "rnn3.weight_ih_l0" in state else 1
        hid = state["rnn.weight_hh_l0"].shape[1] if axis else None
        net = PostNet(cin=cin, ch=ch, axis=axis, blocks=blocks, hid=hid).to(device)
        net.load_state_dict(state)
        net.eval()
        key = cin if axis is None else f"{cin}g"
        groups.setdefault(key, []).append(net)
    if not groups:
        raise SystemExit(f"보정 신경망 가중치가 없습니다: {POSTNET_DIR}/postnet_*.pt")
    if not set(groups) <= {6, 7, "7g"}:
        raise SystemExit(f"알 수 없는 보정 신경망 묶음: {sorted(map(str, groups))}")
    print("보정 신경망 " + ", ".join(f"{k}: {len(n)}개" for k, n in sorted(groups.items(), key=lambda kv: str(kv[0]))), flush=True)
    return groups


def combine(w, p, groups, device):
    """w: noisy [T], p: 투영된 모델 출력 dict(moss, moss_neg, frcrn, sepformer, m2_48k, mpsenet) → 최종 파형 [T]."""
    moss = (p["moss"] + p["moss_neg"]) / 2
    e4 = project(w, WEIGHTS["moss"] * moss + WEIGHTS["frcrn"] * p["frcrn"]
                 + WEIGHTS["sepformer"] * p["sepformer"] + WEIGHTS["m2_48k"] * p["m2_48k"])
    m4 = np.stack([moss, p["frcrn"], p["sepformer"], p["m2_48k"]])
    has7 = 7 in groups or "7g" in groups
    y6 = apply_postnets(groups[6], device, w, m4, e4) if 6 in groups and (GROUP7_WEIGHT < 1 or not has7) else None
    y7 = None
    if has7:
        e5 = project(w, (1 - MP_RATIO) * e4 + MP_RATIO * p["mpsenet"])
        m5 = np.concatenate([m4, p["mpsenet"][None]])
        yc = apply_postnets(groups[7], device, w, m5, e5) if 7 in groups else None
        yg = apply_postnets(groups["7g"], device, w, m5, e5) if "7g" in groups else None
        y7 = yg if yc is None else (yc if yg is None else GRU_WEIGHT * yg + (1 - GRU_WEIGHT) * yc)
    if y6 is None or y7 is None:
        return project(w, y7 if y6 is None else y6)
    return project(w, GROUP7_WEIGHT * y7 + (1 - GROUP7_WEIGHT) * y6)


def enhance_batch(waves, device, work):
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
    outs["mpsenet"] = run_mpsenet(padded, device)
    groups = load_postnets(device)

    results = []
    for i, w in enumerate(padded):
        n = len(w)
        if not np.any(w):
            results.append(np.zeros(lens[i])); continue
        p = {k: project(w, fix_len(v[i], n)) for k, v in outs.items()}
        y = combine(w, p, groups, device)
        results.append(np.nan_to_num(y)[:lens[i]])
    return results


def main():
    parser = argparse.ArgumentParser(description="10조 신호등 2차 챌린지 잡음 제거")
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="output")
    parser.add_argument("--device", default=None, help="cuda:0 또는 cpu (기본: GPU가 있으면 GPU)")
    args = parser.parse_args()

    resolve = lambda t: Path(t).resolve() if (Path(t).is_absolute() or Path(t).exists()) else (ROOT / t).resolve()
    in_dir, out_dir = resolve(args.input), resolve(args.output)
    if not in_dir.is_dir():
        raise SystemExit(f"입력 폴더가 없습니다: {in_dir}")
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"입력 {in_dir} ({len(files)}개) → 출력 {out_dir} | 장치 {device}", flush=True)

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
        enhanced = enhance_batch(waves, device, work) if waves else []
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
