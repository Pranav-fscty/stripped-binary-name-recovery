Local RTX 4050 (6 GB, WSL2) evaluation attempts of models/kaggle_1p5b_large/adapter, 2026-12-18/19 (DECISIONS #91).
try1: CUDA error "device not ready" after the first batch (16/10135).
try2: ran with VRAM spilling to shared memory (5829/6141 MiB, 30 W of 72 W); 336/10135 raw functions in 22 min; stopped.
try3: CUDA error "unknown error" after the first batch, restarted when nvidia-smi showed 0 MiB used.
dxg_errors_2026-12-18.log: WSL GPU driver allocation failures (dmesg) during these attempts.
gpu_poll.log: torch.cuda.mem_get_info() once a minute for 33 min after a WSL restart: 5.318 of 6.439 GB free at
every reading (1.12 GB held outside WSL), below the 5.5 GB threshold set before polling, so no further attempt.
