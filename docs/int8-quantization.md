# 양자화 사용 파라미터와 근거

**AI4I 설비 상태 5분류 · Laya B_margin_500 · INT8 A와 INT8 B 비교**

## 1. 실험 질문

파인튜닝한 Laya의 구조와 판단 방식을 유지하면서, 가중치 정밀도를 낮춰 모델 파일을 얼마나 줄일 수 있는가? 주요 선형층에 이어 토큰 임베딩까지 INT8로 저장하면 파일 크기와 고장 분류 결과가 어떻게 달라지는가?

팀은 `B_margin_500`을 ONNX로 변환한 뒤, 재학습 없이 가중치를 압축하는 **학습 후 가중치 전용 양자화(Weight-Only PTQ)**를 적용했다. **INT8 A는 주요 선형층을, INT8 B는 여기에 토큰 임베딩을 추가로 양자화**한 버전이다. 두 버전의 Kaggle 비교 결과를 바탕으로 B를 Docker 검증 후보로 선정했다.

## 2. INT8 A와 B에 사용한 설정

아래는 팀원 실험 기록에 나온 설정이다. 전달받은 INT8 B의 ONNX 그래프에서 비트 수, 블록 크기, 연산 정밀도 설정, 임베딩 저장 방식을 대조했다.

| 항목 | INT8 A · 선형층 | INT8 B · 선형층과 토큰 임베딩 |
| --- | --- | --- |
| 출발 모델 | `B_margin_500` FP32 ONNX | 동일 |
| 선형층 가중치 | 8비트, 대칭 블록 양자화 | 동일 |
| 대상과 저장 방식 | 상수 가중치를 사용하는 주요 `MatMul`을 `MatMulNBits`로 변환하는 QOperator 방식 | 동일 |
| 블록 크기 | `block_size=64` | 동일 |
| 행렬 곱 실행 설정 | `accuracy_level=1` | 동일 |
| 토큰 임베딩 | FP32 저장 | 부호 있는 INT8 값과 토큰별 FP32 스케일 저장 |
| 토큰 임베딩 조회 | `Gather`로 FP32 행 조회 | `Gather`로 필요한 INT8 행을 조회하고 FP32로 변환한 뒤 행별 스케일을 곱해 복원 |
| 실행 엔진과 평가 | Kaggle, ONNX Runtime `CPUExecutionProvider`, CPU 연산 스레드 2개, 고정 시험 80건 | 동일 |

INT8 B 실물의 `MatMulNBits` **96개 모두** `bits=8`, `block_size=64`, `accuracy_level=1`로 기록돼 있다. 일반 `MatMul` 54개도 그래프에 남아 있다. 토큰 임베딩 텐서는 **256,000행 × 768열의 INT8**, 스케일은 **256,000개의 FP32 값**이다. 실행할 때 `laya_int8_embedding.onnx`와 `laya_int8_embedding.onnx.data`를 같은 폴더에 둔다.

## 3. 무엇을 왜 양자화했는가

### 3.1 왜 가중치만 INT8로 바꿨는가

팀의 초기 Dynamic INT8 시도에서는 정상으로 예측하는 사례가 집중됐다. 팀은 분류 성능을 유지하면서 저장 크기를 줄이기 위해 **가중치는 INT8로 저장하고, 대상 행렬 곱의 활성값 입력은 FP32를 사용하는 설정**으로 바꿨다. Dynamic INT8의 정확도와 혼동행렬은 공유된 요약에 수치로 남아 있지 않다.

선행연구에서도 가중치와 활성값을 따로 평가할 이유가 확인된다. Bondarenko 외는 BERT에 학습 후 양자화를 적용해 8개 GLUE 개발 과제에서 비교했다. 종합 점수는 FP32 **83.06**, 가중치만 8비트로 바꾼 W8A32 **83.23**, 가중치와 활성값을 모두 8비트로 바꾼 W8A8 **71.03**이었다. 각 설정은 시드 5회 결과의 중앙값으로 보고됐다. 이 비교는 Transformer에서 활성값 정밀도를 유지한 후보를 시험하는 근거가 된다. [Bondarenko 외, EMNLP 2021, 표 1](https://aclanthology.org/2021.emnlp-main.627.pdf#page=4)

### 3.2 왜 토큰 임베딩까지 양자화했는가

FP32 토큰 임베딩은 어휘 256,000개에 각각 768차원 벡터를 저장한다. 가중치 하나가 4바이트이므로 원본 테이블은 **256,000 × 768 × 4바이트 = 750 MiB**다. 팀이 사용한 FP32 ONNX 파일 약 1,230.44 MiB 중 **약 61%**를 차지한다. 이 테이블은 주요 선형층의 `MatMul` 대신 토큰 ID로 행을 읽는 `Gather`에 연결되어 있어 INT8 A에서 FP32로 남았다.

같은 mmBERT 계열을 사용한 Tateno의 연구도 어휘 임베딩을 토큰별 대칭 INT8로 저장했다. 필요한 행을 조회한 뒤 행별 스케일을 곱해 복원하는 방식으로, 해당 연구의 a8m ONNX 파일은 **404.3 MiB에서 124.1 MiB로 69.3% 감소**했다. 이는 어휘 테이블이 큰 다국어 모델에서 해당 테이블을 압축하는 직접적인 선례다. Laya의 절감량과 분류 결과는 아래의 A/B 실험에서 확인했다. [Tateno, Bekko Embedding, §7.1](https://arxiv.org/pdf/2607.25180#page=24)

### 3.3 왜 토큰별 스케일을 사용했는가

토큰 하나는 테이블의 한 행에 대응한다. 가중치가 있는 행 $r$에서 원본 원소를 $w_{r,j}$, 스케일을 $s_r$, 저장할 정수값을 $q_{r,j}$라고 하면, 대칭 INT8 양자화와 복원은 다음과 같이 표현할 수 있다.

$$
s_r=\frac{\max_j |w_{r,j}|}{127},\qquad q_{r,j}=\operatorname{round}\left(\frac{w_{r,j}}{s_r}\right),\qquad \widehat{w}_{r,j}=s_r q_{r,j}
$$

테이블 전체에 하나의 스케일을 적용하면 변환 간격이 전체 최대 절댓값에 따라 정해진다. 스케일을 토큰별로 정하면 값의 범위가 작은 행에도 더 촘촘한 간격을 적용할 수 있다. 이 실험에서는 전체 공통 스케일과 토큰별 스케일의 분류 성능을 직접 비교하지 않았다.

INT8 테이블은 **187.50 MiB**, 행마다 FP32 스케일 한 개를 저장하는 비용은 **약 0.98 MiB**다. 이 둘을 합치면 **약 188.48 MiB**이고, 원본 임베딩에서 **약 561.52 MiB**가 줄어든다. 이 계산은 A와 B의 ONNX 파일 크기 차이와 일치한다.

### 3.4 왜 블록 크기 64와 실행 수준 1을 사용했는가

- **`block_size=64`**는 선형층 가중치를 양자화할 때 사용한 블록 크기이며 A/B의 공통 설정이다. 32, 128 등 다른 블록 크기와의 비교는 수행하지 않았으므로 원고에는 적용값으로 기록한다.
- **`accuracy_level`**은 `MatMulNBits` 내부에서 활성값 입력에 사용할 계산 정밀도 설정이다. Level 1은 FP32 입력 계산에 해당하고, Level 4는 내부 INT8 변환을 허용한다. 두 설정을 비교할 때 저장한 가중치 비트 수는 모두 8비트였다. [Microsoft ONNX Runtime GenAI, `accuracy_level` 설정](https://github.com/microsoft/onnxruntime-genai/blob/main/src/python/py/models/builder.py)

팀의 Kaggle CPU 2스레드 비교에서 Level 4는 Level 1보다 **중앙값이 26.9% 길었다**. 따라서 해당 환경에서 더 짧게 측정된 Level 1을 채택했다.

| 설정 | 모델 추론 중앙값 | 모델 추론 p95 |
| --- | ---: | ---: |
| Level 1 | 1,493.60 ms | 1,544.85 ms |
| Level 4 | 1,895.32 ms | 1,938.10 ms |

## 4. Kaggle 비교 결과와 INT8 B 선정

아래 표는 팀원의 Kaggle 평가를 정리한 것이다. FP32 지연과 RSS는 앞서 별도로 측정한 기록이다. A/B의 지연과 RSS는 팀이 CPU 2스레드 조건에서 비교한 값이다. 3.4절은 실행 수준을 비교한 별도 측정이다.

| 지표 | FP32 ONNX | INT8 A · 선형층 | INT8 B · 선형층 + 임베딩 |
| --- | ---: | ---: | ---: |
| ONNX 모델 파일 크기 | 1,230.44 MiB | 889.91 MiB | **328.38 MiB** |
| FP32 ONNX 대비 감소율 | 기준 | 27.68% | **73.31%** |
| 고정 시험 정확도 | 96.25% (77/80) | 96.25% (77/80) | 96.25% (77/80) |
| Macro-F1 | 0.9399 | 0.9399 | 0.9399 |
| 공구 마모 고장 검출 | 5/8 | 5/8 | 5/8 |
| CPU 추론 중앙값 | 약 1,274 ms | 1,490.36 ms | 1,494.14 ms |
| CPU 추론 p95 | 약 1,314 ms | 1,546.79 ms | 1,541.26 ms |
| 추론 후 프로세스 RSS | 약 1,352 MiB | 1,144.46 MiB | 1,158.22 MiB |

**INT8 B는 A보다 ONNX 파일이 561.53 MiB 작았다.** 팀 보고에 따르면 FP32와 A/B가 고정 시험 80건에서 같은 클래스를 선택했으며, 놓친 3건은 모두 공구 마모 고장(UDI `4208`, `4470`, `7511`)을 정상으로 판정한 사례였다. 이 오답 ID는 기존 FP32 Docker 로그와 일치한다. 고정 시험셋은 여러 양자화 설정을 비교할 때 반복 사용됐으므로, 분류 결과는 이 80건에서 관측한 일치로 보고한다.

CPU 추론 중앙값은 A와 B 사이에 **3.78 ms** 차이가 관측됐다. 추론 후 RSS는 B가 A보다 **13.76 MiB 높았다**. 따라서 B의 선정 근거는 **저장 공간 절감과 해당 80건에서의 분류 결과 유지**다. 실행 중 최대 메모리와 MQTT 응답 시간은 목표 Docker 환경에서 측정한다.

### 파일 크기 비교 시 사용할 기준

| 비교 범위 | 기준 파일 | INT8 B 파일 | 감소율 |
| --- | ---: | ---: | ---: |
| Kaggle 양자화 A/B 비교 | FP32 ONNX 1,230.44 MiB | ONNX 328.38 MiB | **73.31%** |
| 로컬 배포 모델 파일 비교 | FP32 `model.safetensors` 1,228.00 MiB | `.onnx` + `.onnx.data` 328.38 MiB | **73.26%** |

로컬에서 확인한 FP32 가중치는 **1,287,653,720바이트**, INT8 B의 두 ONNX 파일 합계는 **344,335,650바이트**다. 이 표의 범위는 추론 모델 파일이며, 토크나이저·설정 파일을 포함한 모델 폴더 전체 또는 압축 ZIP 파일 크기를 비교할 경우에는 별도 항목으로 기록한다.

## 5. 발표에서 인용할 두 가지 근거

| 발표 질문 | 인용할 근거 |
| --- | --- |
| **왜 가중치만 INT8을 적용했는가?** | Bondarenko 외의 BERT 실험에서 W8A32는 FP32에 가까운 GLUE 종합 점수를 유지했다. 활성값까지 8비트로 바꾼 W8A8에서는 점수가 크게 하락했다. [Bondarenko 외, 표 1](https://aclanthology.org/2021.emnlp-main.627.pdf#page=4) |
| **왜 임베딩을 토큰별로 INT8로 압축했는가?** | Tateno의 mmBERT 계열 모델은 어휘 테이블의 행마다 대칭 INT8 스케일을 저장하는 방식으로 ONNX 파일 크기를 줄였다. Laya에서는 임베딩이 원본의 약 61%를 차지했고, A/B 비교에서 임베딩 양자화로 561.53 MiB를 추가 절감했다. [Tateno, §7.1](https://arxiv.org/pdf/2607.25180#page=24) |

## 6. 원고에 옮길 때 확인할 실행 기록

- **양자화 재현 자료**로 FP32 원본 ONNX와 INT8 A/B 변환 코드, `onnxruntime` 버전, 80건별 예측을 남긴다. 초기 Dynamic INT8 성능을 수치로 제시할 경우 당시 예측표에서 정확도와 혼동행렬을 산출한다.
- **Docker 비교**에는 ONNX 로딩을 연결한 뒤 같은 CPU 할당량·RAM 2 GiB·요청 순서·예열 조건을 적용한다. ONNX Runtime의 연산 스레드를 명시적으로 2개로 설정하고, 모델 로딩부터 실행 종료까지의 컨테이너 최대 메모리, 추론 지연, MQTT 왕복 지연, 응답 성공·실패를 기록한다. Kaggle의 추론 후 RSS와 Docker 최대 메모리는 각각 해당 측정 방법과 함께 표기한다. [ONNX Runtime 스레드 관리](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- **속도 해석**에서는 최종 실행 엔진도 기록한다. PyTorch FP32와 ONNX Runtime INT8을 비교한 값은 배포 구성 간의 차이다. 양자화의 지연 효과를 분리해 보려면 같은 ONNX Runtime 설정에서 FP32 ONNX와 INT8 ONNX를 비교한다.

## 참고문헌

1. Y. Bondarenko, M. Nagel, and T. Blankevoort, *Understanding and Overcoming the Challenges of Efficient Transformer Quantization*, Proceedings of EMNLP, 2021, pp. 7947–7969. [ACL Anthology](https://aclanthology.org/2021.emnlp-main.627/)
2. Y. Tateno, *Bekko Embedding: Parameter-Efficient Multilingual Retrieval with Ultra-Compact Encoders*, arXiv:2607.25180, 2026. [arXiv 원문](https://arxiv.org/abs/2607.25180)
