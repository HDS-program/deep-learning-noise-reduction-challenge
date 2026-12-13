# 10조 신호등 · 2차 챌린지 (딥러닝 음성 잡음 제거)

- 팀: 10조 신호등 (한동식, 신효찬)
- 제출 회차: 6회차
- 제출 버전: 브랜치 `hyo-1213257`, 태그는 제출 글에 기재
- 구성 C11: 사전학습 모델 5개 앙상블 + 직접 학습한 보정 신경망 8개 (CNN + 시간·주파수 양방향 GRU)

## 설치

```bash
pip install -r requirements.txt
```

- clearvoice가 numpy<2를 요구해 설치 시 numpy 1.26이 함께 설치됩니다. Python 3.13에서는 numpy를 소스에서 빌드하므로 몇 분 걸릴 수 있습니다.
- 사전학습 모델 가중치는 Git LFS로 올라가 있습니다. 내려받은 뒤 `git lfs pull`로 실제 파일(수십~수백 MB)이 받아졌는지 확인해 주세요. 보정 신경망 가중치(`weights/`, 각 1.1 MB)는 일반 git 파일입니다.

## 추론 실행

저장소 폴더에서 실행합니다. `input/`의 모든 WAV를 처리해 `output/` 바로 아래에 같은 파일명으로 저장합니다.

```bash
python denoise.py
```

- 다른 경로: `python denoise.py --input 입력폴더 --output 출력폴더`
- CPU 강제: `--device cpu` (기본은 GPU가 있으면 GPU)
- 실행 중 추가 다운로드는 하지 않습니다(HF_HUB_OFFLINE=1). 모든 가중치가 저장소에 포함되어 있습니다.
- 출력은 입력과 같은 표본률·채널 수·표본 수·WAV 형식을 유지합니다.
- 실행 시간 참고: T4 GPU에서 Validation 164개(3초) 약 11분

## 처리 과정 (구성 C11)

입력 noisy만 사용하며, 정답(clean) 음성은 쓰지 않습니다.

1. 사전학습 딥러닝 모델 5개로 각각 잡음 제거 (모두 추가 학습하지 않음)
   - MossFormerGAN_SE_16K: 원래 입력과 부호를 뒤집은 입력의 결과 평균
   - FRCRN_SE_16K
   - MossFormer2_SE_48K: 16 kHz → 48 kHz로 바꿔 처리한 뒤 16 kHz로 되돌림
   - SepFormer (DNS4)
   - MP-SENet 공식 DNS 가중치: 입력 RMS를 1로 맞춰 처리한 뒤 되돌림
2. 각 출력을 입력 파형 방향으로 최소제곱 투영해 크기·부호 보정
3. 앙상블
   - 4개 앙상블: MossFormerGAN 0.65 / FRCRN 0.10 / SepFormer 0.05 / MossFormer2 0.20 가중 평균 후 투영
   - 5개 앙상블: 4개 앙상블과 MP-SENet을 0.5 : 0.5로 섞고 투영 (비율은 Train 300개로 정함)
4. 보정 신경망 8개 (Train과 늘린 데이터로 직접 학습, 미분 가능한 PESQ 손실, 8개 모두 같은 구조)
   - 입력(7채널): noisy·모델 5개 출력·5개 앙상블의 로그 크기 스펙트로그램(STFT 512/128, Hann) + 파일 평균 스펙트럼 + 주파수 위치
   - 구조: 팽창 2D CNN 7층(64채널) → 주파수 칸마다 시간 축 양방향 GRU(잔차) → 프레임마다 주파수 축 양방향 GRU(잔차) → 칸별 이득(0~2). 신경망 하나당 파라미터 268,930개
   - 이득을 5개 앙상블 스펙트럼에 곱해 복원하고, 8개 신경망의 출력을 평균한 뒤 마지막에 다시 투영
   - GRU를 붙인 이유: CNN의 시간 수용 범위는 앞뒤 약 0.25초인데, 시간 축 GRU는 3초 전체(앞뒤 모두)를 보고 잡음이 계속 깔리는지·말소리가 어디 있는지 판단함
5. 입력과 같은 표본률·채널 수·표본 수·WAV 형식으로 저장

### 보정 신경망 학습
- 손실: 미분 가능한 PESQ(torch-pesq)만 사용 (크기 MSE 비중을 0.3 → 0.1 → 0.03 → 0.01 → 0으로 낮출수록 처음 보는 잡음·외부 잡음 점수가 함께 오름)
- 학습 데이터 3,888쌍: Train 1,296 + Train 잡음을 다른 음성에 다시 섞은 1,296 + ESC-50 외부 잡음 1,296 (g1~g6)
- g10·g11은 같은 3,888쌍에 Validation 164쌍을 더한 4,052쌍으로 학습(마지막 회차라 실제 잡음 데이터를 모두 사용)
- 설정: 무작위 250프레임(약 2초) 자르기, 배치 16, Adam 1e-3 코사인 감쇠, 60 epoch, 반정밀도(AMP), seed 7~12(g1~g6), 16~17(g10·g11)
- 구성 선택 기준: Validation만 보지 않고 (1) Train 잡음 8종류와 비슷한 ESC 종류를 학습에서 빼고 그 종류로만 시험, (2) 학습에 전혀 쓰지 않은 DEMAND 외부 잡음 17개 환경 + Validation 음성 328쌍으로 시험해서, 둘 다 오를 때만 채택

## 모델과 가중치 경로

| 모델 | 가중치 경로 | 출처 | 라이선스 |
|---|---|---|---|
| MossFormerGAN_SE_16K | checkpoints/MossFormerGAN_SE_16K/ | ClearerVoice-Studio, huggingface.co/alibabasglab/MossFormerGAN_SE_16K | Apache-2.0 |
| FRCRN_SE_16K | checkpoints/FRCRN_SE_16K/ | huggingface.co/alibabasglab/FRCRN_SE_16K | Apache-2.0 |
| MossFormer2_SE_48K | checkpoints/MossFormer2_SE_48K/ | huggingface.co/alibabasglab/MossFormer2_SE_48K | Apache-2.0 |
| SepFormer DNS4 | pretrained/sepformer-dns4-16k/ | SpeechBrain, huggingface.co/speechbrain/sepformer-dns4-16k-enhancement | Apache-2.0 |
| MP-SENet (DNS) | mpsenet/best_ckpt/g_best_dns | github.com/yxlu-0102/MP-SENet (Lu 외, Interspeech 2023) | MIT |
| 보정 신경망 8개 | weights/postnet_g1_seed7.pt ~ postnet_g6_seed12.pt, postnet_g10_seed16.pt, postnet_g11_seed17.pt | 직접 학습 | - |

- 패키지: clearvoice 0.1.2 (github.com/modelscope/ClearerVoice-Studio), speechbrain 1.1.2
- MossFormerGAN 폴더의 판별기 가중치(학습 전용)는 추론에 쓰이지 않아 제외했습니다.
- MP-SENet 모델 코드는 원본 그대로 `mpsenet/`에 두었습니다(`mpsenet/LICENSE`, `SOURCE.md`).

## 결과 (PESQ-WB)

| 구성 | Validation 164개 | DEMAND 외부 잡음 328쌍 | 히든 |
|---|---|---|---|
| 잡음 입력 | 1.3947 | 1.5365 | - |
| 예제 CNN (배포 가중치) | 1.6922 | - | - |
| 1회차: 사전학습 4개 앙상블 + 고역 선반 필터 (`submission-1`) | 3.2742 | - | 2.9092 |
| 2회차: MP-SENet 미세조정 + 학습 전후 가중치 앙상블 (`submission-2`) | 3.3047 | - | 2.8575 |
| 사전학습 5개 앙상블 (보정 전) | 3.2881 | 2.9111 | - |
| 3회차 구성 C: CNN 보정 신경망 3개 (`submission-3b`) | 3.8825 | 3.6037 | 3.6799 |
| CNN 64채널 4개, PESQ 손실만 | 3.9090 | 3.6367 | - |
| GRU 2개 0.85 + CNN 4개 0.15 | 3.9487 | 3.6832 | - |
| GRU 4개 평균 | 3.9588 | 3.6894 | - |
| 4회차 구성 C9: GRU 6개 평균 (`submission-4`) | 3.9607 | 3.6944 | 3.7453 |
| C9 + GRU 1개(g9, Train만 학습) | 3.9614 | 3.6964 | - |
| 5회차 구성 C10: GRU 9개 평균 (g10·g11은 Train+Val 학습, `submission-5`) | 측정 불가* | 측정 불가* | 3.7491 |
| **6회차 구성 C11: C10에서 가장 약한 g9를 뺀 GRU 8개 (제출)** | 측정 불가* | 측정 불가* | - |

오염 없는 시험(LibriSpeech test-clean 음성 328개 × DEMAND 잡음, 어떤 신경망도 학습에 안 쓴 음성·잡음): C9 3.9215 / C10 3.9250 / **C11 3.9257**. g9는 이 시험에서 단독 점수가 가장 낮은 신경망(3.8736)이며, Train만으로 학습해 기존 6개와 성격도 같아 평균에 더하는 이득이 없었습니다(C9 + g9 +0.0003).

\* g10·g11은 Validation으로 학습했고, DEMAND 시험 쌍도 Validation 음성을 쓰므로 두 시험 모두 이 신경망에는 공정하지 않습니다(DEMAND 3.7057은 음성을 미리 본 효과가 섞인 값이라 판단에 쓰지 않음). Train만으로 학습한 g9를 더한 결과(두 시험 모두 +0.001)로 신경망을 더해도 손해가 없음을 확인하고, 마지막 회차라 실제 데이터를 모두 쓴 신경망을 함께 넣었습니다.

- 버린 시도(위 두 시험에서 오르지 않음): 위상 보정 신경망, 합성 유색 잡음 추가, ZipEnhancer 입력 추가, 웅성거림 데이터, 3초 전체 학습, GRU 2묶음·은닉 2배, 칸마다 모델 섞기, 90 epoch 학습(Validation은 그대로인데 외부 잡음 −0.03, 과적합), 이득 세기 조절(γ 0.9~1.1, 모두 손해), 신경망 단계 시간 이동 TTA(−0.003~−0.009)

검증 환경: Kaggle (T4 GPU, Python 3.13), clearvoice 0.1.2, speechbrain 1.1.2. 4회차 때 3회차 제출본(09d31fb)을 새로 받아 `denoise.py`와 `weights/`만 C9로 바꾼 뒤 Validation 164개를 처음부터 실행해 3.9603을 얻었습니다(학습 환경 값 3.9607). 5회차는 `denoise.py`를 바꾸지 않고 `weights/`에 같은 구조의 신경망 3개만 더했고, 6회차는 그중 g9 하나만 뺐습니다(코드가 weights/의 GRU 신경망을 모두 평균함).

## 참고
- PESQ를 직접 최적화하면 지표만 좋아지고 실제 음질은 덜 좋아질 수 있습니다(Goodhart의 법칙, arXiv:2406.03460).
- 외부 잡음 데이터(학습): K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM MM 2015 (CC BY-NC)
- 외부 잡음 데이터(시험 전용, 학습에 쓰지 않음): J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database: A database of multichannel environmental noise recordings," J. Acoust. Soc. Am. 133(5 Suppl.), p. 3591, 2013. 데이터: Zenodo 1227121 (CC BY-SA 3.0)
- 미분 가능한 PESQ: github.com/audiolabs/torch-pesq
