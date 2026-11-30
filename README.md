# 딥러닝 음성 잡음 제거 챌린지

- 팀명: 신호등 (10조)
- 제출 회차: 2회차
- 제출 버전: 브랜치 `dongsik`, 태그 `submission-2`
- 작성: 한동식 (1회차 제출은 신효찬 버전, 태그 `submission-1`)

## 방법
MP-SENet(크기 스펙트럼과 위상 스펙트럼을 병렬로 복원하는 모델) 가중치 두 개의 출력을 평균하는 방식입니다. 1회차 제출(사전학습 모델 4개 앙상블)과는 다른 모델 계열을 쓰고, 그중 하나를 배포 Train 데이터로 직접 미세조정했습니다.

1. 가중치 A: MP-SENet 공개 사전학습 가중치(DNS Challenge 데이터로 학습). 추가 학습 없이 씁니다.
2. 가중치 B: A를 배포 Train 1,296쌍으로 미세조정한 가중치입니다.
3. 각 가중치마다 입력을 STFT hop(100샘플)의 1/8씩 앞으로 밀어 8번 처리하고, 되돌린 뒤 평균합니다(시간 이동 평균, TTA).
4. 두 가중치의 결과를 평균해 저장합니다.

입력 RMS를 1로 맞춰 처리한 뒤 원래 크기로 되돌리는 부분은 원본 MP-SENet 추론과 같습니다. 처리 중 Clean 음성은 쓰지 않습니다.

### 미세조정 설정 (가중치 B)
- 1단계: A에서 시작, lr 5e-5, 배치 2, 2초 구간, 약 3 epoch(40분, Colab T4)
- 2단계: 1단계 결과에서 이어서, lr 2e-5, PESQ 판별기 손실 비중 0.05 → 0.3. Validation이 가장 높았던 1 epoch 지점을 씀
- 손실: 원 논문 설정(크기, 위상, 복소 스펙트럼, STFT 일관성, 시간 파형 L1, PESQ 판별기)
- 코드: `dongsik/finetune_mpsenet.py`, 조합 비교: `dongsik/ensemble_eval.py`, 실험 기록: `dongsik/README.md`

## 설치와 실행
```bash
pip install -r requirements.txt
python denoise.py                      # input/ → output/
python denoise.py --input input --output output
```
input 폴더의 모든 WAV 파일을 처리해 같은 파일명으로 output 폴더에 저장합니다(16 kHz, 모노, 길이 그대로). 실행 중 인터넷 다운로드는 없습니다. GPU가 있으면 GPU를 쓰고, 없으면 CPU로 동작합니다.

## 가중치 위치
| 가중치 | 경로 | 크기 |
|---|---|---|
| A: 사전학습(DNS) | `dongsik/mpsenet/best_ckpt/g_best_dns` | 약 9 MB |
| B: 미세조정 | `weights/mpsenet_ft2/g_finetuned` | 약 9 MB |

두 파일 모두 GitHub 파일 크기 제한(100 MB)보다 작아 Git LFS 없이 일반 커밋으로 올렸습니다.

## Validation 결과 (164개 파일 평균)
| 방법 | PESQ-WB | SNR (dB) |
|---|---|---|
| MP-SENet DNS 가중치 A만 (학습 없이) | 3.1757 | 18.23 |
| 미세조정 1단계만 | 3.2320 | 19.47 |
| 가중치 B만 + TTA 8번 | 3.2561 | - |
| 1회차 제출 (신효찬, 사전학습 4개 앙상블 + 고역 필터, 태그 `submission-1`) | 3.2742 | 17.29 |
| **2회차 제출: A + B, 각 TTA 8번 후 평균 (이 버전)** | **3.3047** | **19.12** |

학습 전 가중치(A)와 학습 후 가중치(B)를 평균하면 각각보다 점수가 높았습니다. A는 다양한 잡음으로 학습되어 처음 보는 잡음에 강하고, B는 배포 데이터에 맞춰져 있어 서로 보완하는 것으로 판단했습니다. Hidden Test에는 Train에 없는 잡음이 들어 있어, B만 쓰는 것보다 A를 함께 쓰는 쪽이 안전하다고 보고 이 버전을 골랐습니다.

## 코드 출처
- MP-SENet: Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra", Interspeech 2023 (arXiv 2305.13686). 모델 코드와 사전학습 가중치는 https://github.com/yxlu-0102/MP-SENet (commit 89932cf, MIT License)에서 가져와 `dongsik/mpsenet/`에 그대로 두었습니다(`dongsik/mpsenet/LICENSE`, `SOURCE.md`).
- `denoise.py`, `dongsik/finetune_mpsenet.py`, `dongsik/ensemble_eval.py`는 이 챌린지용으로 새로 작성했습니다.

## 테스트 환경
Google Colab (Python 3.12, T4 GPU)
