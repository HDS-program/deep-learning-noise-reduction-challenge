"""한동식: MP-SENet 체크포인트 자기 앙상블 × 시간 이동 평균(TTA) 조합을 Validation으로 비교.

같은 MP-SENet 계열에서 학습 단계가 다른 가중치(사전학습 DNS, 미세조정 1, 미세조정 2 등)의 출력을 평균하고,
각 가중치마다 입력을 hop의 1/8씩 밀어 처리한 결과를 최대 8개까지 평균한다(학습 없음).
모델마다 8가지 이동 결과를 한 번만 계산해 두고, 조합만 바꿔 PESQ-WB·SNR을 계산한다.

사용 예 (Colab):
  python dongsik/ensemble_eval.py --data /content/drive/MyDrive/deep_learning_noise_reduction_challenge \
      --ckpt zs=dongsik/mpsenet/best_ckpt/g_best_dns \
      --ckpt ft1=/content/drive/MyDrive/dongsik_runs/mpsenet_ft_1/g_finetuned \
      --ckpt ft2=/content/drive/MyDrive/dongsik_runs/mpsenet_ft_2/g_finetuned \
      --out /content/drive/MyDrive/dongsik_runs/ensemble_1
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from finetune_mpsenet import AttrDict, MPNet, enhance, load_split, safe_pesq   # 같은 폴더의 학습 스크립트


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="이름=경로 (여러 번 지정)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tta", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    va_df, noisy, clean = load_split(Path(args.data), "validation")
    clean = clean.astype(np.float64)

    names, outs = [], {}
    for item in args.ckpt:
        name, path = item.split("=", 1)
        h = AttrDict(json.loads((Path(path).parent / "config.json").read_text()))
        model = MPNet(h).to(device)
        model.load_state_dict(torch.load(path, map_location=device)["generator"])
        model.eval()
        shifts = [round(k * h.hop_size / args.max_tta) for k in range(args.max_tta)]
        arr = np.zeros((len(shifts), len(noisy), noisy.shape[1]), dtype=np.float32)
        with torch.no_grad():
            for i in range(len(noisy)):
                x = torch.from_numpy(noisy[i:i + 1]).to(device)
                for j, s in enumerate(shifts):
                    arr[j, i] = enhance(model, x, h, (s,)).cpu().numpy()[0]
        names.append(name); outs[name] = arr
        print(f"{name}: {len(shifts)}가지 이동 결과 계산 완료 ({path})", flush=True)
        del model; torch.cuda.empty_cache()

    # max_tta=8일 때 이동 순서는 0, 1/8, 2/8, ... hop. TTA n개는 그중 균등 간격 n개를 고름 (n=4 → 0, 2/8, 4/8, 6/8)
    tta_sets = {n: list(range(0, args.max_tta, args.max_tta // n)) for n in (1, 2, 4, 8) if n <= args.max_tta and args.max_tta % n == 0}
    rows = []
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            for n, idx in tta_sets.items():
                est = np.mean([outs[c][idx].mean(0) for c in combo], axis=0).astype(np.float64)
                p = np.array([safe_pesq(c, e) or np.nan for c, e in zip(clean, est)], dtype=float)
                s = 10 * np.log10(np.sum(clean ** 2, 1) / np.maximum(np.sum((clean - est) ** 2, 1), 1e-12))
                rows.append({"모델": "+".join(combo), "TTA": n, "PESQ": np.nanmean(p), "SNR": s.mean()})
                print(f"  {'+'.join(combo):18s} TTA {n}:  PESQ {np.nanmean(p):.4f}  SNR {s.mean():.2f}", flush=True)
    res = pd.DataFrame(rows).sort_values("PESQ", ascending=False)
    res.to_csv(out / "ensemble_results.csv", index=False, encoding="utf-8-sig")
    print("\n상위 10개 (참고: 신효찬 앙상블 3.2742)")
    print(res.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
