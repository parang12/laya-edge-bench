<div align="center">

# Laya Edge Bench

**IoT 엣지에서 Laya를 실행하고, 경량화에 따른 판단 성능과 자원 사용량의 변화를 비교합니다.**

![MQTT](https://img.shields.io/badge/Telemetry-MQTT-663399)
![Laya](https://img.shields.io/badge/Decision%20Model-Laya-2563EB)
![Status](https://img.shields.io/badge/Status-3%20Models%20Benchmarked-2563EB)

[Docker 측정 실행](#docker-측정-실행) · [모델 다운로드](#모델-다운로드) · [비교 결과](#비교-결과) · [실행 기록](./results/ai4i-1040/README.md)

</div>

## 프로젝트 소개

AI4I 센서 데이터로 설비의 **정상과 네 가지 고장 유형**을 구분하는 Laya 모델을 경량화합니다. 기준 FP32, INT8 양자화 모델, 지식 증류로 학습한 소형 FP32 모델이 **같은 CPU·RAM 제한의 Docker 가상 IoT 게이트웨이**에서 얼마나 정확하고 빠르게 응답하는지 비교합니다.

기준 모델은 파인튜닝한 `B_margin_500`입니다. 세 모델에 같은 시험 기록을 재생하고, 전체 정확도와 함께 **공구 마모 고장을 얼마나 놓치는지**, 경량화 뒤 **메모리와 MQTT 응답 시간이 얼마나 달라지는지** 확인합니다.

## 디렉터리 구조

```text
laya-edge-bench/
├── docs/             # 파인튜닝·경량화 기록과 Docker 가이드
├── notebooks/        # 파인튜닝·MQTT 실험 노트북
├── data/             # 센서 오차 입력 1,040건과 생성 코드
├── results/          # 세 모델의 세 차례 측정과 비교 그래프
└── model_bench/       # Docker 실행 설정 · MQTT 측정 CLI · Windows 앱 및 실행 파일
```

[실험 노트북](./notebooks/) · [기준선 거리 특징 비교 기록](./docs/ai4i_margin_sweep.md)

## Docker 측정 실행

[Docker 실행 및 측정 가이드](./docs/docker-benchmark.md)에 세 모델의 볼륨 설정, 게이트웨이 실행, 반복 측정과 결과 저장 절차를 정리했습니다.

Windows에서 측정 도구가 시험 센서값을 재생하고 결과를 기록합니다. Laya 추론과 MQTT 브로커는 Docker에서 실행합니다. 기본 게이트웨이 조건은 **CPU 2코어 분량 · RAM 2 GiB · 스왑 없음**입니다.

| 측정 | 실행 방법 | 저장 형식 |
|---|---|---|
| 연결과 응답 확인 | [Windows 측정 앱](./model_bench/모델_측정_실행.cmd)에서 **Docker MQTT · 100회** | Excel |
| 최종 비교 재현 | `benchmark_ai4i_test.py`로 [센서 오차 입력 1,040건](./data/ai4i_sensor_stress/) 전송 | 요약 JSON, 요청별 CSV·JSONL |

Windows 앱의 **모델 검증 · 80건**과 **MQTT 테스트 · 100회**는 PC 내부에서 모델을 구동하는 개발용 모드입니다.

시험 데이터는 Stefan Matzka의 [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))에서 팀 분할에 따라 80건을 골라 측정 도구의 입력 형식으로 변환한 것입니다. [기준 모델 학습 및 데이터 분할](./docs/ai4i-b-margin-500-finetuning.md)

[Laya 원본 저장소](https://github.com/NandhaKishorM/laya) · [Laya Multilingual 모델](https://huggingface.co/convaiinnovations/laya-multilingual) · [경량화 기법 선정 근거](./docs/compression-design.md)

## 시스템 구성

아래는 AI4I 경량화 모델을 비교하는 **Docker 가상 게이트웨이 구성**입니다. MQTT 브로커와 추론 게이트웨이는 Docker에서 각각 실행합니다. 게이트웨이는 전용 Docker 볼륨에서 모델을 불러옵니다.

~~~mermaid
flowchart LR
    P["호스트 PC<br/>가상 센서 · 측정 도구"] <-->|"센서 요청 · 판단 응답"| B["Docker<br/>MQTT 브로커"]
    subgraph EDGE["Docker 가상 IoT 게이트웨이"]
        G["게이트웨이 처리부"] <-->|"모델 입력 · 판정 결과"| M["Laya 추론"]
        V[("Docker 모델 볼륨")] -.->|"/model · 읽기 전용"| M
    end
    B <-->|"센서 요청 · 판단 응답"| G
~~~

호스트 PC에서 발행한 센서 메시지를 게이트웨이가 MQTT로 받고, 컨테이너 안에서 모델을 실행합니다. 게이트웨이는 결과를 MQTT로 발행하고, 호스트의 측정 도구가 응답을 받아 정확도와 왕복 지연을 기록합니다.

기준 FP32, INT8, 소형 학생 FP32를 같은 CPU·RAM 제한에서 하나씩 실행합니다. 모델별 실행 성공 여부, 최대 메모리, 모델 호출 지연과 MQTT 왕복 지연을 기록합니다.

### 추가 상태·대응 판단 시나리오

별도 컨베이어 시나리오에서는 가상 온도 센서로 정상, 온도 이상, 메시지 끊김과 복구를 재현할 계획입니다. 게이트웨이는 최근 온도, 연속 이상 횟수, 마지막 메시지 이후 경과 시간을 묶어 모델에 전달합니다. 메시지가 끊기면 게이트웨이의 타이머가 판단을 시작합니다.

| 판단 작업 | 모델에 묻는 질문 | 선택지 |
|---|---|---|
| **상태 판단** | 최근 센서값과 수신 기록에서 어떤 상태가 관측되는가? | 정상 · 센서값 이상 · 데이터 수신 중단 |
| **대응 판단** | 관측된 상태에서 게이트웨이가 어떤 대응을 해야 하는가? | 계속 관측 · 경고 발생 · 연결 점검 요청 |

센서 종류와 단위, 관측 구간, 정상 범위와 수신 중단 기준은 팀에서 합의합니다. 시나리오별로 기대 상태와 기대 대응을 미리 기록합니다. 수신 중단은 게이트웨이가 관측한 상태로 채점하며, 원인을 구분하는 실험에는 추가 신호를 사용합니다.

## 모델 다운로드

| 모델 | 다운로드 | 실행 형식 |
|---|---|---|
| **기준 Laya** | [B_margin_500 FP32](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-b-margin-fp32) | PyTorch |
| **양자화 Laya** | [INT8 B](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-int8-embedding) | ONNX Runtime CPU |
| **증류 Laya** | [FP32 학생 S2](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-student-fp32) | PyTorch |

## 비교 결과

원본 시험 80건과 센서 오차를 더한 변형 960건을 묶어 **모델마다 1,040건을 세 차례** 전송했습니다. 원본 분류 성능은 80건 기준이며, 최대 메모리와 MQTT 왕복 p95는 회차별 측정값 3개의 중앙값입니다.

| 지표 | 기준 Laya | 양자화 Laya | 증류 Laya |
|---|---:|---:|---:|
| 원본 80건 정확도 | 96.25% (77/80) | 96.25% (77/80) | 93.75% (75/80) |
| 원본 공구 마모 검출 | 5/8 | 5/8 | 3/8 |
| 컨테이너 최대 메모리 | 2,048.0 MiB | 768.2 MiB | 1,629.1 MiB |
| MQTT 왕복 p95 | 604.1 ms | 731.5 ms | 298.7 ms |
| 응답 성공 | 3,120/3,120 | 3,120/3,120 | 3,120/3,120 |

양자화 Laya는 원본과 변형을 포함한 1,040건에서 기준 Laya와 같은 판정을 내리면서 최대 메모리 중앙값을 62.5% 줄였습니다. 증류 Laya는 MQTT 왕복 p95를 50.6% 줄였고, 원본 공구 마모 사례 두 건을 추가로 정상으로 판정했습니다.

[측정 원자료와 비교 그래프](./results/ai4i-1040/README.md) · [양자화 설정](./docs/int8-quantization.md) · [지식 증류 설정](./docs/knowledge-distillation.md)

실험에는 AI4I 합성 데이터와 Windows 호스트의 Docker 환경을 사용했습니다. 양자화 모델은 ONNX Runtime, 기준 모델과 학생 모델은 PyTorch에서 실행했으므로 관측한 지연은 모델과 실행 엔진을 함께 포함한 결과입니다.
