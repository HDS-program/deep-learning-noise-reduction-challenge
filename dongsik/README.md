# 한동식 실험 — 사전학습 SepFormer를 Train 데이터로 미세조정

2차 챌린지 1회차에서 신효찬의 사전학습 모델 앙상블(태그 `submission-1`)과 비교하기 위해 진행한 실험입니다.
앙상블은 사전학습 모델을 **추가 학습 없이** 사용하고, 이 실험은 그중 하나인 SepFormer를 **우리 Train 데이터로 직접 학습**시켜 효과를 확인합니다.

## 방법
- 출발점: SpeechBrain `sepformer-dns4-16k-enhancement` (Apache-2.0). 저장소 `pretrained/sepformer-dns4-16k/` 가중치를 그대로 사용
- 학습 데이터: 배포 Train 1,296쌍 (외부 데이터 없음)
- 손실: SI-SNR (SepFormer의 원래 학습 손실, Le Roux 외 2019)
- 설정: Adam, 학습률 1e-5, 배치 2, 혼합 정밀도(fp16), 기울기 클리핑 5.0, seed 0, 학습 시간 상한 12분 → 715스텝(2번째 epoch 진행 중 종료), Google Colab T4 GPU
- 평가: 출력이 입력보다 크기가 크고 부호가 뒤집혀 나오는 문제가 있어, 출력을 **입력(noisy) 파형 방향으로 최소제곱 투영** `y·<x,y>/<y,y>`해 크기·부호를 맞춘 뒤 Validation 164개로 PESQ-WB와 SNR을 계산 (clean은 채점에만 사용)

## 결과 (Validation 164개)
| 구성 | PESQ-WB | SNR (dB) |
|---|---|---|
| SepFormer DNS4 그대로 (zero-shot) | 2.3208 | 15.82 |
| **SepFormer DNS4 + Train 미세조정 (이 실험)** | **2.3798** | **16.86** |
| 참고: 사전학습 4개 앙상블 + 고역 필터 (신효찬, 태그 `submission-1`) | 3.2743 | 17.29 |

- 13.6분 학습만으로 PESQ +0.059, SNR +1.04 dB가 올랐고, 학습 중 Train SI-SNR(100스텝 평균)도 14.9 → 16.4 dB로 올랐습니다.
- 학습 전 점수가 신효찬이 같은 모델로 측정한 값(2.3208)과 같아, 두 실험이 같은 조건에서 비교됨을 확인했습니다.
- 앙상블의 점수가 더 높아 1회차 제출은 앙상블(`submission-1`)로 정했습니다.

세부 수치는 `result_sepformer_ft_1.json`에 있습니다. 미세조정 가중치(약 110MB)는 제출본이 아니므로 저장소에 올리지 않았습니다.

## 실행
```bash
pip install -r requirements.txt pesq==0.0.4
git lfs pull   # pretrained/sepformer-dns4-16k 가중치
python dongsik/finetune_sepformer.py --data <데이터 폴더> \
    --sepformer pretrained/sepformer-dns4-16k --out <결과 폴더> --minutes 12
```

## 다음 계획
- 학습 시간을 늘리고(여러 epoch) 학습률을 조정해 미세조정 효과가 계속 오르는지 확인
- 미세조정한 모델을 앙상블의 SepFormer 자리에 넣었을 때 앙상블 점수가 오르는지 확인

## 참고 문헌
- C. Subakan, M. Ravanelli, S. Cornell, M. Bronzi, J. Zhong, "Attention is All You Need in Speech Separation," Proc. IEEE ICASSP, 2021. https://arxiv.org/abs/2010.13154
- J. Le Roux, S. Wisdom, H. Erdogan, J. R. Hershey, "SDR – Half-baked or Well Done?," Proc. IEEE ICASSP, 2019. https://ieeexplore.ieee.org/document/8683855
- SpeechBrain SepFormer DNS4 모델 카드: https://huggingface.co/speechbrain/sepformer-dns4-16k-enhancement
