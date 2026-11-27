# 10조 신호등 · 2차 챌린지 (딥러닝 음성 잡음 제거)

- 팀: 10조 신호등 (한동식, 신효찬)
- 제출 회차: 1회차 (최초 제출)
- 제출 버전: 태그 `submission-1` (커밋 해시는 제출 글에 기재)

## 설치

```bash
pip install -r requirements.txt
```

- clearvoice가 numpy<2를 요구해 설치 시 numpy 1.26이 함께 설치됩니다. Python 3.13에서는 numpy를 소스에서 빌드하므로 몇 분 걸릴 수 있습니다.
- 모델 가중치는 Git LFS로 올라가 있습니다. 내려받은 뒤 `git lfs pull`로 실제 파일(수십~수백 MB)이 받아졌는지 확인해 주세요.

## 추론 실행

저장소 폴더에서 실행합니다. `input/`의 모든 WAV를 처리해 `output/` 바로 아래에 같은 파일명으로 저장합니다.

```bash
python denoise.py
```

- 다른 경로: `python denoise.py --input 입력폴더 --output 출력폴더`
- CPU 강제: `--device cpu` (기본은 GPU가 있으면 GPU)
- 실행 중 추가 다운로드는 하지 않습니다(HF_HUB_OFFLINE=1). 모든 가중치가 저장소에 포함되어 있습니다.
- 출력은 입력과 같은 표본률·채널 수·표본 수·WAV 형식을 유지합니다.

## 처리 과정 (구성 B)

1. 사전학습 딥러닝 모델 4개로 각각 잡음 제거 (Train으로 추가 학습하지 않음)
   - MossFormerGAN_SE_16K: 원래 입력과 부호를 뒤집은 입력의 결과 평균 (테스트 시 증강)
   - FRCRN_SE_16K
   - MossFormer2_SE_48K: 16 kHz → 48 kHz로 바꿔 처리한 뒤 16 kHz로 되돌림
   - SepFormer (DNS4)
2. 각 출력을 입력 파형 방향으로 최소제곱 투영해 크기·부호 보정 (입력만 사용)
3. 가중 평균 0.65 / 0.10 / 0.20 / 0.05 후 다시 투영. 비율은 Train 240개(무작위, seed 0)에서 60가지 조합을 비교해 정함
4. 고역 선반 필터: 2.5 kHz 이하 0 dB → 3.5 kHz 이상 -10 dB (FIR 513탭, 위상 지연 없음). Train과 Validation에서 모두 오르는 것을 확인

## 모델과 가중치 경로

| 모델 | 가중치 경로 | 출처 | 라이선스 |
|---|---|---|---|
| MossFormerGAN_SE_16K | checkpoints/MossFormerGAN_SE_16K/ | ClearerVoice-Studio, huggingface.co/alibabasglab/MossFormerGAN_SE_16K | Apache-2.0 |
| FRCRN_SE_16K | checkpoints/FRCRN_SE_16K/ | huggingface.co/alibabasglab/FRCRN_SE_16K | Apache-2.0 |
| MossFormer2_SE_48K | checkpoints/MossFormer2_SE_48K/ | huggingface.co/alibabasglab/MossFormer2_SE_48K | Apache-2.0 |
| SepFormer DNS4 | pretrained/sepformer-dns4-16k/ | SpeechBrain, huggingface.co/speechbrain/sepformer-dns4-16k-enhancement | Apache-2.0 |

- 패키지: clearvoice 0.1.2 (github.com/modelscope/ClearerVoice-Studio), speechbrain 1.1.2
- MossFormerGAN 폴더의 판별기 가중치(학습 전용)는 추론에 쓰이지 않아 제외했습니다.

## Validation 결과 (164개, 제출 방식 그대로 실행)

| 구성 | PESQ-WB | SNR (dB) |
|---|---|---|
| 잡음 입력 | 1.3947 | 9.63 |
| 예제 CNN (배포 가중치) | 1.6922 | 13.06 |
| MossFormerGAN_SE_16K 단독 | 3.1352 | 18.91 |
| 앙상블 (구성 A, `--mode A`) | 3.2105 | 18.85 |
| **앙상블 + 고역 선반 필터 (구성 B, 제출)** | **3.2742** | **17.29** |

검증 환경: Google Colab (T4 GPU, Python 3.13), torch 2.14.1, clearvoice 0.1.2, speechbrain 1.1.2.
