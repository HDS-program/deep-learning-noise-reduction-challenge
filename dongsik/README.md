# 한동식 실험 기록

## 실험 2 — MP-SENet을 Train 데이터로 미세조정 (2차 챌린지 2회차 제출, 태그 `submission-2`)

신효찬의 앙상블(사전학습 모델 4개를 추가 학습 없이 평균)과 다른 방식으로, **앙상블에 없는 모델 계열인 MP-SENet 하나를 우리 데이터로 직접 학습**시킵니다.

- 모델: MP-SENet (Lu, Ai, Ling, Interspeech 2023, MIT). 압축 크기 스펙트럼과 위상 스펙트럼을 병렬로 복원하고, 실제 PESQ를 예측하도록 함께 학습되는 판별기(metric discriminator)를 씀. 원본 코드·가중치는 `mpsenet/` (출처는 `mpsenet/SOURCE.md`)
- 학습·평가 코드: `finetune_mpsenet.py` (우리 데이터 3초·16 kHz, Colab T4 단일 GPU용으로 새로 작성). 손실은 원 논문 설정 그대로
- 원본 코드 특성: 어텐션이 (배치×주파수) 축을 순서로 처리해 메모리가 배치 크기의 제곱으로 늘어남(배치 8 평가 시 22 GB 필요). 사전학습 가중치가 이 동작으로 학습됐으므로 코드는 그대로 두고, 평가는 원본 추론처럼 파일 하나씩, 학습은 배치 2로 진행

### 결과 (Validation 164개)
| 구성 | PESQ-WB | SNR (dB) |
|---|---|---|
| MP-SENet VoiceBank 가중치 (학습 없이) | 1.7914 | 10.99 |
| MP-SENet DNS 가중치 (학습 없이) | 3.1757 | 18.23 |
| **MP-SENet DNS + Train 미세조정 (40분, lr 5e-5)** | **3.2320** | **19.47** |
| **위 미세조정 + 시간 이동 평균(TTA 4번)** | **3.2480** | **19.61** |
| 위 미세조정에서 PESQ 판별기 비중 0.3으로 이어서 학습(40분) 최고 | 3.2358 | 19.49 |
| 위 판별기 0.3 학습 결과 + TTA 8번 | 3.2561 | - |
| **DNS 가중치(학습 없이) + 판별기 0.3 학습 결과, 각 TTA 8번 후 평균 (제출)** | **3.3047** | **19.12** |
| 참고: 신효찬 사전학습 4개 앙상블 + 고역 필터 (`submission-1`) | 3.2742 | 17.29 |

- 학습 전 가중치와 학습 후 가중치의 출력을 평균하면 각각보다 +0.05 높음. 두 가중치가 서로 다른 실수를 하기 때문으로 보이며, 조합 비교는 `ensemble_eval.py`로 진행
- 시간 이동 평균(입력을 hop의 1/4씩 밀어 4번 처리 후 평균)은 학습 없이 +0.016
- PESQ 판별기 비중을 0.05 → 0.3으로 올려 이어서 학습하면 첫 epoch만 +0.004이고 이후 하락. 이미 최적점 근처라 같은 데이터로 더 학습하면 과적합되는 것으로 판단(`result_mpsenet_ft_2_and_tta.json`)
- 사전학습 데이터의 잡음 다양성이 성능을 크게 좌우함: 잡음 종류가 적은 VoiceBank 가중치는 1.79, 다양한 DNS 가중치는 3.18
- 미세조정 epoch별: 3.2283 → 3.1905 → 3.2307 → 3.2320 (판별기와 함께 학습하는 GAN 방식이라 점수가 출렁임). 세부 수치는 `result_mpsenet_ft_1.json`
- 모델 1개(9 MB)로 4개 앙상블(534 MB)에 PESQ 0.042 차이까지 접근했고, SNR은 2 dB 이상 높음


---

## 실험 1 — 사전학습 SepFormer를 Train 데이터로 미세조정

2차 챌린지 1회차에서 신효찬의 사전학습 모델 앙상블(태그 `submission-1`)과 비교하기 위해 진행한 실험입니다.
앙상블은 사전학습 모델을 **추가 학습 없이** 사용하고, 이 실험은 그중 하나인 SepFormer를 **우리 Train 데이터로 직접 학습**시켜 효과를 확인합니다.

### 방법
- 출발점: SpeechBrain `sepformer-dns4-16k-enhancement` (Apache-2.0). 저장소 `pretrained/sepformer-dns4-16k/` 가중치를 그대로 사용
- 학습 데이터: 배포 Train 1,296쌍 (외부 데이터 없음)
- 손실: SI-SNR (SepFormer의 원래 학습 손실, Le Roux 외 2019)
- 설정: Adam, 학습률 1e-5, 배치 2, 혼합 정밀도(fp16), 기울기 클리핑 5.0, seed 0, 학습 시간 상한 12분 → 715스텝(2번째 epoch 진행 중 종료), Google Colab T4 GPU
- 평가: 출력이 입력보다 크기가 크고 부호가 뒤집혀 나오는 문제가 있어, 출력을 **입력(noisy) 파형 방향으로 최소제곱 투영** `y·<x,y>/<y,y>`해 크기·부호를 맞춘 뒤 Validation 164개로 PESQ-WB와 SNR을 계산 (clean은 채점에만 사용)

### 결과 (Validation 164개)
| 구성 | PESQ-WB | SNR (dB) |
|---|---|---|
| SepFormer DNS4 그대로 (zero-shot) | 2.3208 | 15.82 |
| **SepFormer DNS4 + Train 미세조정 (이 실험)** | **2.3798** | **16.86** |
| 참고: 사전학습 4개 앙상블 + 고역 필터 (신효찬, 태그 `submission-1`) | 3.2743 | 17.29 |

- 13.6분 학습만으로 PESQ +0.059, SNR +1.04 dB가 올랐고, 학습 중 Train SI-SNR(100스텝 평균)도 14.9 → 16.4 dB로 올랐습니다.
- 학습 전 점수가 신효찬이 같은 모델로 측정한 값(2.3208)과 같아, 두 실험이 같은 조건에서 비교됨을 확인했습니다.
- 앙상블의 점수가 더 높아 1회차 제출은 앙상블(`submission-1`)로 정했습니다.

세부 수치는 `result_sepformer_ft_1.json`에 있습니다. 미세조정 가중치(약 110MB)는 제출본이 아니므로 저장소에 올리지 않았습니다.

### 실행
```bash
pip install -r requirements.txt pesq==0.0.4
git lfs pull   # pretrained/sepformer-dns4-16k 가중치
python dongsik/finetune_sepformer.py --data <데이터 폴더> \
    --sepformer pretrained/sepformer-dns4-16k --out <결과 폴더> --minutes 12
```

### 다음 계획 (당시)
- 학습 시간을 늘리고(여러 epoch) 학습률을 조정해 미세조정 효과가 계속 오르는지 확인
- 미세조정한 모델을 앙상블의 SepFormer 자리에 넣었을 때 앙상블 점수가 오르는지 확인

## 참고 문헌
- C. Subakan, M. Ravanelli, S. Cornell, M. Bronzi, J. Zhong, "Attention is All You Need in Speech Separation," Proc. IEEE ICASSP, 2021. https://arxiv.org/abs/2010.13154
- J. Le Roux, S. Wisdom, H. Erdogan, J. R. Hershey, "SDR – Half-baked or Well Done?," Proc. IEEE ICASSP, 2019. https://ieeexplore.ieee.org/document/8683855
- SpeechBrain SepFormer DNS4 모델 카드: https://huggingface.co/speechbrain/sepformer-dns4-16k-enhancement
- Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra," Proc. Interspeech, 2023. https://arxiv.org/abs/2305.13686
