# 재현 방법

## 준비 항목

- 호환되는 JetPack/CUDA가 설치된 NVIDIA Jetson Orin Nano
- CUDA를 활성화해 빌드한 `llama.cpp`
- 정식으로 받은 Qwen3.5-2B BF16 GGUF 파일
- 장치와 호환되는 Nsight Systems 및 Nsight Compute

## 로컬 경로 설정

실제 경로는 shell에서 설정하며 저장소에 커밋하지 않는다.

```bash
export LLAMA_BENCH=/absolute/path/to/llama-bench
export MODEL=/absolute/path/to/model.gguf
export NCU=/absolute/path/to/ncu
export NSYS=/absolute/path/to/nsys
```

## 장치 상태 설정

[`../scripts/prepare_device.sh`](../scripts/prepare_device.sh)는 `sudo`를 사용해 Jetson의 전력 모드와 clock 상태를 바꾸므로 실행 전에 내용을 확인해야 한다.

## 전체 prefill 측정

```bash
./scripts/run_prefill_benchmark.sh
```

스크립트는 `B=384`와 `B=512`를 각각 다섯 번 실행하고 원본 로그를 `artifacts-private/`에 저장한다.

## 선택 커널 profiling

discovery profiling에서 `launch-skip=5`가 두 shape의 동일한 GEMM launch를 선택하는지 먼저 확인한다.

```bash
./scripts/profile_ffn_kernel.sh 384 run1
./scripts/profile_ffn_kernel.sh 512 run2
```

Profiler report는 기본적으로 공개하지 않는다. 필요한 숫자만 익명화한 CSV로 옮기기 전에 경로, hostname, 계정명과 식별정보가 포함됐는지 확인한다.

## 공개 그래프 생성

```bash
python3 scripts/plot_results.py
```
