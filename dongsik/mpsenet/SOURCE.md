# MP-SENet 원본 코드 출처

- 저장소: https://github.com/yxlu-0102/MP-SENet (커밋 89932cf, MIT License — 이 폴더의 LICENSE 참고)
- 논문: Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra," Proc. Interspeech, 2023. https://arxiv.org/abs/2305.13686
- 그대로 가져온 파일: `models/model.py`, `models/transformer.py`, `models/discriminator.py`, `utils.py`
- 사전학습 가중치: `best_ckpt/g_best_dns`(DNS Challenge 데이터로 학습), `best_ckpt/g_best_vb`(VoiceBank+DEMAND로 학습), `best_ckpt/config.json`
- 학습·평가·추론 코드는 우리 데이터(3초, 16 kHz)와 Colab 단일 GPU에 맞게 새로 작성: `../finetune_mpsenet.py`
