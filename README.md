# B=512가 B=384보다 느려 보인 이유

이 프로젝트는 간단한 Roofline 이론 예측으로 시작했지만, 실제 측정은 예상대로 움직이지 않았다. Jetson Orin Nano에서 Qwen3.5-2B BF16의 FFN projection 하나를 분석했을 때, 이상적인 모델은 `B=186` 부근에서 memory-bound와 compute-bound가 바뀔 것으로 예측했다. 그러나 `B=512`까지 측정해도 ridge를 넘지 않았고, ridge에 가장 가까운 지점도 가장 큰 입력이 아니라 `B=384`였다.

이 차이를 그래프 오류나 일회성 측정으로 넘기지 않았다. 전체 모델과 단일 커널을 따로 반복 측정해 두 범위의 결과가 왜 다르게 움직이는지 확인했다.

> 원본 보고서, 수업 양식, NVIDIA 화면 캡처, 원본 profiler report, 모델 파일은 포함하지 않았다. 이 저장소에는 새로 작성한 계산·실행 코드, 익명화한 측정값, 해당 측정값으로 다시 만든 그래프만 들어 있다.

## 추가 실험이 필요했던 결과

선택한 FFN 커널은 `B=512`에서 효율이 낮아졌지만, 전체 prefill 처리량은 오히려 증가했다.

| 측정 범위 | B=384 | B=512 | 변화 |
|---|---:|---:|---:|
| 전체 prefill 처리량 | 916.24 ± 32.67 token/s | 992.18 ± 38.02 token/s | **+8.3%** |
| 선택한 FFN 커널 성능 | 9.636 ± 0.538 TFLOP/s | 8.564 ± 0.230 TFLOP/s | **-11.1%** |

![전체 모델과 단일 커널의 변화](results/figures/macro_micro_change.svg)

두 결과는 모순이 아니다. `llama-bench`는 attention, GDN, 다른 projection, CUDA Graph 실행과 호출 오버헤드를 포함한 전체 prefill을 측정한다. Nsight Compute는 그중 선택한 FFN 커널 한 번을 측정한다. 단일 커널의 TFLOP/s가 낮아졌다는 사실만으로 전체 모델의 처리량도 낮아졌다고 결론 내릴 수 없다.

## 이상 현상을 어떻게 확인했는가

최종 프로젝트 전에 작은 행렬곱 실습으로 profiling 순서를 익혔다. Nsight Systems로 응용프로그램에서 시간이 쓰이는 위치를 찾고, Nsight Compute로 선택한 커널이 느린 이유를 확인했다. 최종 분석에서도 두 도구의 측정 범위를 계속 분리했다.

`B=8...512` 본 실험에서 예상하지 못한 `B=384` 정점이 나타난 뒤 다음 세 가지를 추가로 확인했다.

1. `B=384`와 `B=512`의 전체 prefill을 각각 다섯 번 반복했다.
2. 응용프로그램 수준의 추세가 이어지는지 확인하기 위해 `B=320...512` 구간을 별도로 측정했다.
3. discovery profiling으로 같은 launch가 선택되는지 확인한 다음, `384, 512, 512, 384, 384, 512` 순서로 조건별 Nsight Compute report 세 개를 수집했다.

교차 순서는 의도적으로 사용했다. 모든 `B=512` 측정이 실험 후반에 몰려 같은 순서 편향을 받는 상황을 줄이기 위한 선택이었다.

## 선택한 커널 안에서 무엇이 달라졌는가

두 조건 모두 같은 `128x128` BF16 Tensor Core GEMM 커널과 같은 block size를 사용했다.

| 지표 | B=384 | B=512 | 변화 |
|---|---:|---:|---:|
| 실행시간 | 1004.896 ± 54.710 µs | 1505.312 ± 40.226 µs | +49.8% |
| SoC 전송량 | 63.248 ± 3.125 MB | 93.635 ± 0.606 MB | +48.0% |
| 연산집약도 | 153.046 ± 7.782 FLOP/byte | 137.612 ± 0.892 FLOP/byte | -10.1% |
| L2 hit rate | 85.235 ± 0.810% | 83.119 ± 0.161% | -2.116%p |
| Tensor Active | 64.503 ± 4.044% | 68.404 ± 0.661% | +3.901%p |
| 평균 SM 주파수 | 906.998 ± 87.308 MHz | 778.932 ± 38.118 MHz | -14.1% |

연산량과 grid size는 33.3% 증가했지만, SoC 전송량은 48.0%, 실행시간은 49.8% 증가했다. 연산량보다 데이터 이동이 더 빠르게 늘면서 연산집약도가 낮아졌다. Tensor Active는 오히려 증가했기 때문에 “Tensor Core를 사용하지 않아서 느려졌다”는 설명은 맞지 않는다.

관찰된 평균 SM 주파수 감소도 영향을 줬을 가능성이 있다. 하지만 Nsight Compute replay마다 온도를 기록하지 않았기 때문에 열 스로틀링의 증거라고 단정하지 않았다.

## 이론과 실측 범위

```text
ridge point = 17 TFLOP/s / 102.4 GB/s = 166.016 FLOP/byte
ideal Bcrit = 186.13
```

측정한 모든 지점은 이론적인 ridge 아래에 있었고, 실측 연산집약도는 단조롭게 증가하지 않았다. 따라서 결론은 `Bcrit > 512`가 아니라 **B ≤ 512의 측정 범위에서 실측 전환점을 식별하지 못했다**이다. 측정하지 않은 구간까지 숫자로 단정할 근거가 없어서 최종 보고서의 표현도 이 문장으로 수정했다.

![실측 Roofline 지점](results/figures/roofline.svg)

## 이 프로젝트에서 얻은 결론

- 이상적인 Roofline 계산은 출발점이며, 실제 메모리 전송량을 대신할 수 없다.
- 입력 shape에 따라 cache 재사용, tiling 방식, SoC까지 이동하는 데이터양이 달라질 수 있다.
- `nsys`는 응용프로그램의 시간이 어디에서 쓰이는지 찾고, 선택한 `ncu` profile은 특정 커널이 느린 이유를 확인하는 데 사용한다.
- 전체 모델의 token/s와 단일 커널의 TFLOP/s는 서로 다른 범위의 결과로 보고해야 한다.
- 예상 밖의 결과는 반복해서 확인해야 하지만, 최종 결론은 실제로 측정한 범위를 넘으면 안 된다.

전체 진행 과정은 [`docs/experiment-trail.md`](docs/experiment-trail.md)에 정리했다.

## 공개 결과 재현

계산과 그래프 생성 코드는 Python 표준 라이브러리만 사용한다.

```bash
python3 -m unittest discover -s tests
python3 src/roofline.py --batch 384
python3 scripts/plot_results.py
```

Jetson에서 사용하는 명령 템플릿은 [`docs/reproduction.md`](docs/reproduction.md)에 정리했다. 원본 로그와 profiler report는 Git에서 제외한 `artifacts-private/`에 저장된다.

## 저장소 구조

```text
.
├── README.md
├── src/                  # Roofline 계산
├── scripts/              # benchmark, profiler, 그래프 생성 코드
├── results/              # 익명화한 측정 결과
├── docs/                 # 측정 방법, 실험 과정, 결과, 한계, 재현 방법
├── tests/
├── LICENSE
├── NOTICE.md
└── .gitignore
```

## 공동 작업 표기

이 프로젝트는 2인 공동 작업이며 두 사람의 기여도는 같다. 역할을 따로 나누지 않고 이론 계산, 장치 설정, profiling, 반복 측정, 결과 검증, 해석, 문서 작성 전 과정에 함께 참여했다. 한 사람이 먼저 진행한 작업은 다른 사람이 다시 확인하는 방식으로 서로의 결과를 교차 검증했다.

> **Equal contribution:** Both members worked together across the full project. When one member led a task, the other independently checked the setup, measurements, calculations, and interpretation.
