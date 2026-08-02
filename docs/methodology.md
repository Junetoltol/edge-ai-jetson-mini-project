# 측정 방법

## 전체 응용프로그램과 단일 커널 분리

서로 다른 질문에 답하기 위해 측정 범위를 두 단계로 나눴다.

1. `llama-bench`는 모든 모델 커널과 호출 오버헤드를 포함한 전체 prefill 처리량을 측정한다.
2. Nsight Compute는 선택한 FFN rising-projection 커널 한 번의 counter를 측정한다.

첫 번째 결과는 전체 모델이 초당 더 많은 token을 처리하는지 알려준다. 두 번째 결과는 선택한 커널이 장치를 어떻게 사용했는지 설명하는 데 도움이 된다.

## 분석 연산과 이상적인 모델

Qwen3.5-2B BF16의 hidden dimension은 `D=2048`, intermediate dimension은 `F=6144`다. 다음 FFN rising projection 하나를 분석했다.

```text
x[B x D] * W[D x F]
```

BF16 데이터의 계산식은 다음과 같다.

```text
FLOPs = 2 * B * D * F
ideal bytes = 2 * (B*D + D*F + B*F)
ideal arithmetic intensity = FLOPs / ideal bytes
```

17 TFLOP/s와 102.4 GB/s를 적용하면 이론적인 ridge는 166.016 FLOP/byte, 이상적인 `Bcrit`은 186.13이다.

## 장치 조건 통제

`MAXN_SUPER`와 `jetson_clocks`를 적용했다. profiling 전에 GPU 1020 MHz, EMC 3199 MHz 상태를 확인했다. 모델, context, GPU offload, Flash Attention, batch size, microbatch size는 동일하게 유지했다.

## 본 실험

prompt token row를 `B=8, 32, 64, 96, 128, 160, 192, 256, 384, 512`로 바꿨다. 먼저 Nsight Systems로 전체 prefill/decode timeline을 확인했다. 그다음 Nsight Compute로 선택한 GEMM 관련 launch의 Speed Of Light, memory workload, compute workload, warp state, launch statistics를 수집했다.

application replay와 비활성화된 clock control을 사용했으며 `launch-skip=5`, `launch-count=1`로 비교 지점을 선택했다. 공개 CSV에는 최종 보고서 표에서 모든 지표를 제시한 여섯 지점을 남겼다.

## B=384와 B=512 추가 실험

본 실험 결과가 비단조적으로 나타났기 때문에 서로 다른 실행에서 임의의 launch 두 개를 바로 비교하지 않았다. discovery profile로 `launch-skip=5`가 두 shape에서 같은 내부 커널을 선택하는지 먼저 확인했다. 문서에서는 긴 내부 이름을 반복하는 대신 “동일한 `128x128` BF16 Tensor Core GEMM 커널”이라고 설명했다.

전체 prefill은 조건별 다섯 번 측정했다. 선택한 커널은 다음 교차 순서로 조건별 세 번 측정했다.

```text
384 → 512 → 512 → 384 → 384 → 512
```

표에는 평균과 표본 표준편차를 사용했다. 별도의 `B=320...512` sweep은 반복 비교값과 섞지 않고 두 번째 응용프로그램 수준 확인 자료로 남겼다.

## 유도한 지표

```text
실측 연산집약도 = 2*B*D*F / SoC Bytes
달성 성능 = 2*B*D*F / Duration
```

각 반복 측정에서 지표를 먼저 계산한 뒤 평균과 표준편차를 구했다. 변화율과 백분율 값 사이의 차이인 `%p`를 구분해서 표시했다.
