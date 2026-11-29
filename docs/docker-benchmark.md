# Docker 게이트웨이 MQTT 벤치마크

Windows PC에서 AI4I 시험 데이터를 MQTT로 재생하고, Docker 게이트웨이에서 기준 Laya·양자화 Laya·증류 Laya의 분류 성능과 지연시간을 비교합니다. Windows 측정 앱은 100회 실행과 Excel 내보내기를 지원합니다. 세 모델의 최종 비교에는 [원본 및 센서 오차 입력 1,040건](../data/ai4i_sensor_stress/README.md)과 명령줄 도구를 사용합니다.

```text
Windows 측정 도구 ↔ Mosquitto 브로커 ↔ Laya 추론 게이트웨이
                      Docker Desktop 컨테이너 2개
                                      /model ← Docker 모델 볼륨
```

Windows의 측정 도구가 센서값을 보내면, 브로커가 Docker 내부의 추론 게이트웨이에 전달합니다. 게이트웨이는 모델을 실행해 예측값과 추론 시간을 반환합니다. 측정 도구는 예측값을 정답과 대조하고 MQTT 왕복 시간을 기록합니다.

## 1. 준비

Git, Python 3.12, Docker Desktop이 설치된 Windows에서 PowerShell을 엽니다. Docker Desktop을 실행하고 아래 명령에서 `docker info`의 출력이 `linux`인지 확인합니다. 최초 이미지 빌드와 패키지 설치에는 인터넷 연결이 필요합니다. 이후 MQTT 통신과 모델 추론은 PC 안에서 이루어집니다. [Docker Desktop 설치 안내](https://docs.docker.com/desktop/setup/install/windows-install/)

```powershell
git clone https://github.com/parang12/laya-edge-bench.git
Set-Location .\laya-edge-bench

docker info --format '{{.OSType}}'
docker compose version
py -3.12 -m venv .\model_bench\.venv
.\model_bench\.venv\Scripts\python.exe -m pip install -r .\model_bench\requirements.txt
```

세 모델 ZIP을 [GitHub Releases](https://github.com/parang12/laya-edge-bench/releases)에서 내려받아 압축을 풉니다. 다음 단계에서는 `rl_agent_config.json`, `questions.json`, `run_config.json`, `encoder/`, `tokenizer/`가 바로 아래에 있는 폴더를 지정합니다.

| 모델 | 릴리스 파일 | 가중치 또는 그래프 |
|---|---|---|
| 기준 Laya | [`laya-ai4i-fp32-B_margin_500.zip`](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-b-margin-fp32) | `model.safetensors` |
| 양자화 Laya | [`Laya_INT8_B.zip`](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-int8-embedding) | `laya_int8_embedding.onnx`와 `laya_int8_embedding.onnx.data` |
| 증류 Laya | [`laya-ai4i-student-fp32-S2_kd_a05_T2_e32.zip`](https://github.com/parang12/laya-edge-bench/releases/tag/ai4i-student-fp32) | `model.safetensors` |

양자화 모델의 두 ONNX 파일은 같은 폴더에 둡니다. 학습 재개용 `checkpoint_latest/`가 함께 들어 있다면 상위 폴더의 가중치를 사용합니다.

센서값과 정답은 저장소의 [고정 시험 사례 80건](../model_bench/ai4i_test_cases.json)에 포함되어 있습니다. 이 파일은 설비 예지보전용 합성 데이터인 AI4I 2020에서 선택한 사례를 기록합니다. [UCI AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C)

## 2. 모델을 Docker 볼륨에 복사

아래 예시는 기준 모델입니다. 모델마다 서로 다른 볼륨 이름을 사용하고, 압축을 푼 위치를 지정합니다. 최초 복사는 빈 볼륨에서 실행합니다. 같은 모델을 다시 측정할 때는 볼륨을 재사용합니다. 게이트웨이는 볼륨을 `/model`에 읽기 전용으로 연결합니다.

```powershell
$modelDir = (Resolve-Path 'C:\models\laya-ai4i-fp32-B_margin_500').Path
$env:LAYA_MODEL_VOLUME = 'laya-edge-bench-model-b-margin-500'
$env:LAYA_MODEL_LABEL = 'laya-ai4i-fp32-B_margin_500'
$env:LAYA_ONNX_FILE = ''

docker volume create $env:LAYA_MODEL_VOLUME
docker run --rm --network none `
  --mount "type=bind,source=$modelDir,target=/source,readonly" `
  --mount "type=volume,source=$env:LAYA_MODEL_VOLUME,target=/target,volume-nocopy" `
  python:3.12-slim sh -ceu 'test -f /source/rl_agent_config.json; if find /target -mindepth 1 -print -quit | grep -q .; then echo target_volume_must_be_empty >&2; exit 1; fi; cp -a /source/. /target/; diff -qr /source /target'
```

세 모델을 각각 복사한 뒤에도 측정할 모델에 맞춰 아래 환경 변수를 설정합니다.

| 모델 | `LAYA_MODEL_VOLUME` 예시 | `LAYA_MODEL_LABEL` | `LAYA_ONNX_FILE` |
|---|---|---|---|
| 기준 Laya | `laya-edge-bench-model-b-margin-500` | `laya-ai4i-fp32-B_margin_500` | 빈 문자열 |
| 양자화 Laya | `laya-edge-bench-model-int8-b` | `laya-ai4i-onnx-int8-b-margin-500` | `laya_int8_embedding.onnx` |
| 증류 Laya | `laya-edge-bench-model-student-s2` | `laya-ai4i-student-fp32-S2_kd_a05_T2_e32` | 빈 문자열 |

## 3. 게이트웨이 실행

같은 PowerShell에서 CPU 2코어 분량, 컨테이너 메모리 2 GiB, 추론 스레드 2개를 지정합니다. Compose는 메모리 한도와 메모리·스왑 합계 한도를 같은 값으로 설정하므로 게이트웨이는 스왑을 사용하지 않습니다. 기준·증류 모델은 PyTorch, 양자화 모델은 ONNX Runtime CPU를 사용합니다. [Docker 메모리·스왑 설정](https://docs.docker.com/engine/containers/resource_constraints/#--memory-swap-details)

```powershell
$env:LAYA_GATEWAY_CPUS = '2'
$env:LAYA_GATEWAY_MEMORY = '2g'
$env:LAYA_TORCH_THREADS = '2'
$env:LAYA_MQTT_PORT = '18883'

docker compose -f .\model_bench\compose.yaml up -d --build
docker compose -f .\model_bench\compose.yaml ps
docker compose -f .\model_bench\compose.yaml logs --tail 30 gateway
```

게이트웨이는 모델을 읽고 예열 추론 3회를 실행합니다. 로그에 `Gateway ready. Model:`과 선택한 모델 이름이 보이면 측정할 수 있습니다. 같은 이미지를 재사용할 때는 `--build`를 생략합니다. Docker Desktop의 **Containers → laya-edge-bench**에서도 브로커와 게이트웨이의 상태 및 로그를 확인할 수 있습니다. [Docker Desktop 컨테이너 화면](https://docs.docker.com/desktop/use-desktop/container/)

## 4. 연결 확인과 최종 1,040건 측정

### 연결 확인

아래 명령으로 MQTT 요청 5건을 보냅니다. 측정 앱을 쓸 경우 저장소 최상위 폴더에서 `.\model_bench\모델_측정_실행.cmd`를 실행하고 **Docker MQTT · 100회**를 누릅니다. 이 버튼은 Docker 볼륨의 모델을 사용합니다. 측정 후 **엑셀로 내보내기**를 누르면 요약과 요청별 결과를 저장할 수 있습니다.

```powershell
.\model_bench\.venv\Scripts\python.exe .\model_bench\benchmark_mqtt.py --requests 5 --output results/local/docker-mqtt-smoke.json
```

### 최종 비교 재현

모델에 맞게 볼륨·라벨·ONNX 환경 변수를 설정하고, 실행마다 게이트웨이를 새로 만들어 로딩과 예열부터 최대 메모리를 기록합니다. 아래 명령을 실행하고 새 모델의 `Gateway ready` 로그를 확인합니다.

```powershell
docker compose -f .\model_bench\compose.yaml up -d --no-build --force-recreate --no-deps gateway
docker compose -f .\model_bench\compose.yaml logs --tail 30 gateway
```

아래는 기준 Laya 1회차 예시입니다. 모델마다 식별값을 바꾸고, 출력 폴더는 실행마다 새 이름을 지정합니다.

```powershell
$modelSha = '419add916f11a3b6a144022efbe24f8d2b8014641f1635713dd77409379c2958'
.\model_bench\.venv\Scripts\python.exe .\model_bench\benchmark_ai4i_test.py `
  data/ai4i_sensor_stress/ai4i_sensor_stress_1040.json `
  results/local/round1_fp32 $env:LAYA_MQTT_PORT $modelSha
```

| 모델 | 측정 결과의 모델 SHA-256 |
|---|---|
| 기준 Laya | `419add916f11a3b6a144022efbe24f8d2b8014641f1635713dd77409379c2958` |
| 양자화 Laya | `224b37d9e65bc5810603db76c08070861823ab7707a0c66204147e5c74694eac` |
| 증류 Laya | `5b486796bd0da8a998f57fedb59826affeb11f52a8c7f721aa5c3b452f81c5ce` |

두 FP32 모델은 `model.safetensors`의 SHA-256입니다. INT8 B는 그래프 파일 바이트에 `.onnx.data` 파일 바이트를 이어 붙인 스트림의 SHA-256입니다. 명령 인수의 식별값은 결과에 기록되므로 사용한 파일을 확인한 뒤 전달합니다.

요청은 입력 파일 순서대로 한 건씩 보내며 QoS 1과 요청당 10초 제한을 적용합니다. 1회차는 **기준 → 양자화 → 증류**, 2회차는 **증류 → 양자화 → 기준**, 3회차는 **양자화 → 기준 → 증류** 순서로 실행합니다. 각 실행은 `summary.json`, `requests.csv`, `requests.jsonl`을 저장합니다. [공개 측정 기록](../results/ai4i-1040/README.md)

연결 확인과 기존 반복 부하 테스트에는 `benchmark_mqtt.py`를 사용할 수 있습니다. 이 도구의 `--requests 1000`은 80개 원본과 20개 반복 요청의 순서를 10회 재생하는 구성입니다.

## 5. 결과 읽기

| 항목 | 계산 방법 |
| --- | --- |
| 응답 성공·시간 초과·오류 | 전체 전송 요청을 기준으로 집계합니다. |
| 정확도·Macro-F1·유형별 재현율 | 원본 성능은 `noise_level=clean`인 80건으로 계산합니다. 센서 오차에 대한 민감도는 중간·큰 오차 각 480건에서 따로 계산합니다. Macro-F1은 5개 유형의 F1을 같은 비중으로 평균합니다. |
| 추론 지연 `inference_ms` | 게이트웨이의 모델 호출 직전부터 결과 반환까지입니다. |
| MQTT 왕복 지연 `total_ms` | Windows에서 요청을 발행하기 직전부터 해당 응답을 받을 때까지입니다. 브로커 전달, 게이트웨이 처리와 추론이 포함됩니다. |
| 게이트웨이 최대 메모리 | 게이트웨이 컨테이너의 cgroup `memory.peak`입니다. 모델 로딩, 예열, 요청 처리 중 최대값을 포함합니다. |

지연은 응답에 성공한 요청만 대상으로 중앙값과 p95를 계산합니다. p95는 전체 성공 요청 중 약 95%가 그 시간 이내에 처리됐음을 뜻합니다. 같은 PC에서 비교할 때는 게이트웨이 자원 한도, 입력 순서, 요청 수, 시간 제한을 맞춥니다.

실패 건은 응답 집계에 포함하며 성공한 분류로 세지 않습니다. `gateway.features`의 `margin`으로 공통 16개 입력 특징을 사용했는지 확인할 수 있습니다. `gateway.runtime`과 `dataset_sha256`도 함께 확인합니다. 공개 결과는 Windows x86 호스트의 Docker 측정이며, 다른 하드웨어에서의 메모리와 지연은 별도로 측정합니다.

## 6. 문제 확인과 종료

| 증상 | 확인 방법 |
| --- | --- |
| Docker에 연결되지 않음 | Docker Desktop을 시작하고 `docker info --format '{{.OSType}}'`의 출력이 `linux`인지 확인합니다. |
| `Gateway ready`가 나오지 않음 | `docker compose -f .\model_bench\compose.yaml ps -a`와 게이트웨이 로그를 확인합니다. 외부 볼륨 이름과 필수 모델 파일을 확인합니다. |
| 게이트웨이가 모델 로딩 중 종료됨 | `docker inspect laya-edge-bench-gateway-1 --format '{{.State.OOMKilled}}'`가 `true`이면 메모리 한도에 도달해 종료된 것입니다. |
| MQTT 연결 실패 또는 포트 충돌 | 브로커가 `127.0.0.1:18883`에서 실행 중인지 확인합니다. 포트를 변경했으면 Compose를 다시 실행하고 측정 도구에 같은 포트를 지정합니다. |

작업이 끝나면 아래 명령으로 컨테이너를 종료합니다. 외부 모델 볼륨은 다음 측정을 위해 보관됩니다.

```powershell
docker compose -f .\model_bench\compose.yaml down
```
