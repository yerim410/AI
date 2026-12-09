# Jetson AGX Orin 실습 결과 분석

2026년 12월 9일에 측정한 원본 로그 [results.csv](./results.csv)를 분석했다. 추론 15행과 폐루프 주행 12행이 모두 같은 보드와 전원 모드에서 기록됐다.

## 1. 실험 조건

| 항목 | 조건 |
| --- | --- |
| 하드웨어 | Jetson AGX Orin, 로그 호스트 `agxorin-desktop` |
| 전원 모드와 CPU | `pmode:0002`인 30 W 모드, 활성 CPU 코어 `0–7` |
| 기준 정책 | 도메인 랜덤화를 적용한 `base_pilotnet_dr.onnx`과 정적 INT8 양자화 모델 `base_pilotnet_dr_int8_qdq.onnx` |
| 추가 정책 | BC→RL 미세조정 정책 `ppo_bc12.onnx`, 개인 정책 `my_policy_best.onnx` |
| PilotNet 입출력 | 이미지 `(N, 3, 66, 200)`에서 조향 `(N, 1)`을 예측 |
| 추론 | ONNX Runtime에서 실제로 기록된 CPU·CUDA·TensorRT FP16 실행 경로, 배치 1 |
| 주행 | TinyTrack 폐루프. 강의 실습 설정은 공개 트랙 A·B·C, 시드 0이며 레벨 평가의 스타일 시드는 7 |

강의자료 18쪽의 추론 측정 절차는 워밍업 20회 후 300회 측정이다. p50은 지연의 중앙값, p99는 99백분위수다. 표의 **p50 평균**은 동일 조건에서 기록된 각 실행의 p50을 산술평균한 값이다. **p99 범위**는 실행별 p99의 최솟값과 최댓값, **최대 관측**은 같은 조건에서 기록된 `max_ms` 중 가장 큰 값이다. 주행 표의 진행도와 이탈 지표는 CSV의 `completion`과 `offtrack`에 각각 100을 곱했다.

## 2. 배치 1 추론 지연

| 모델 | 실제 EP | CPU 스레드 설정 | 실행 수 | p50 평균 (ms) | p99 범위 (ms) | 최대 관측 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 원본 PilotNet | CPU | 1 | 2 | 3.1047 | 3.1175–3.1368 | 3.1538 |
| 원본 PilotNet | CPU | 2 | 2 | 1.6823 | 1.7093–1.7094 | 1.7602 |
| 원본 PilotNet | CPU | 4 | 2 | 0.9536 | 0.9848–0.9870 | 1.0084 |
| 원본 PilotNet | CPU | 8 | 2 | 0.5846 | 0.6672–0.8700 | 1.0828 |
| 원본 PilotNet | CUDA | 2 | 2 | 1.1770 | 1.2671–1.2926 | 1.3060 |
| 원본 PilotNet | TensorRT FP16 | 2 | 2 | **0.5381** | 0.5790–0.5869 | 0.5918 |
| INT8 QDQ PilotNet | CPU | 2 | 2 | 0.9816 | 1.0084–1.0098 | 1.0196 |
| 내 정책 | TensorRT FP16 | 2 | 1 | 0.5541 | 0.5953 | 0.7722 |

- 원본 모델의 CPU 1→8스레드 p50은 **3.1047→0.5846 ms**로, 지연 기준 **5.31배**의 속도 향상이 있었다. CUDA는 CPU 2스레드보다 빨랐고 CPU 4·8스레드보다 느렸다. 강의자료 20쪽에 따르면, 이처럼 작은 배치에서 작은 모델을 실행하면 커널 실행과 동기화 비용이 CUDA 지연에 상대적으로 크게 반영될 수 있다. 이 실험은 각 비용의 프로파일을 수집하지 않았다.
- TensorRT FP16은 원본 CPU 2스레드보다 p50이 **68.0%**, CUDA보다 **54.3%** 낮았다. CPU 8스레드와의 p50 차이는 약 **0.0466 ms**로 작았지만, 두 실행에서 기록한 p99는 TensorRT FP16이 모두 낮았다. CPU 8스레드는 두 실행의 p50이 비슷했어도 p99가 **0.6672 ms**와 **0.8700 ms**로 달랐다.
- 같은 CPU 2스레드에서 QDQ 모델의 p50은 **1.6823→0.9816 ms**로 **41.7%** 줄었다. 강의자료 24쪽의 파일 크기 **1.0→0.28 MB**는 강의의 참조값이다.

강의자료 19쪽의 TensorRT FP16 **0.20 ms**는 이전 MAXN 보드에서 `trtexec`로 측정한 값이다. 이번 30 W 측정과는 전원 모드와 측정 도구가 모두 다르다. 전원 모드의 영향은 동일 모델을 같은 도구와 옵션으로 비교해야 파악할 수 있다.

## 3. TensorRT 엔진 빌드와 INT8

`bench_trt.sh base_pilotnet_dr_int8_qdq.onnx int8` 실행에서 `DequantizeLinear`의 `isQuantized` 타입 검사 오류가 발생했다. 실패한 노드와 실제 텐서 타입은 확보된 로그로 특정하기 어렵다. CSV의 QDQ 지연과 주행 점수는 `ep=CPU`로 기록됐으며, TensorRT INT8 엔진의 벤치마크 수치는 미확보 상태다. 표의 TensorRT FP16 수치는 `lab_latency.py`의 ONNX Runtime 실행에서 나왔다.

`trtexec`의 GPU Compute Time은 GPU가 추론 커널을 실행한 시간이다. Host Latency에는 GPU 연산 시간과 입출력 전송 시간이 포함되며, 호스트가 추론을 요청하는 작업은 Enqueue Time으로 확인한다. 엔진의 연산 시간과 센서 입력부터 조향 명령이 적용될 때까지의 지연을 해석할 때는 측정 범위를 확인해야 한다. [NVIDIA TensorRT `trtexec` 지표](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html#benchmarking-network)

## 4. 폐루프 기준 점수와 내 정책

| 모델·평가 조건 | 실제 EP | 교수 노트북 CPU 점수 | Orin 점수 | 진행도 (%) | 이탈 지표 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 원본 PilotNet · 기본 · 지연 0 | CPU | 89.29 | 89.29 | 100.0 | 0.0 |
| 원본 PilotNet · 기본 · 지연 0 | CUDA | 89.29 | 89.29 | 100.0 | 0.0 |
| INT8 QDQ PilotNet · 기본 · 지연 0 | CPU | 89.30 | 89.30 | 100.0 | 0.0 |
| `ppo_bc12.onnx` · L2 · 지연 0 | CPU | — | 23.26 | 57.3 | 100.0 |
| `my_policy_best.onnx` · L3 · 지연 0 | CPU | — | 35.30 | 79.9 | 100.0 |

원본 CPU의 기본 조건은 두 기록 모두 89.29점이었다. 원본과 QDQ의 **0.01점** 차이는 이 조건의 측정에서 관찰된 차이다. 일반적인 정확도 차이를 평가하려면 시드를 바꾼 반복 주행이 필요하다. PPO와 내 정책은 서로 다른 레벨에서 평가됐다. 내 정책은 L3에서 진행도 **79.9%**와 이탈을 기록했으며, 별도의 배치 1 TensorRT FP16 추론은 p50 **0.5541 ms**, p99 **0.5953 ms**였다. 14주차 `self_eval.json`과 비교하려면 같은 L3 조건의 기준 점수가 필요하다.

## 5. 조향 지연과 주행 점수

같은 원본 PilotNet을 CPU 2스레드로 실행하고 조향 지연을 바꿨다. `--delay k`는 `k`프레임 전에 계산한 조향을 현재 프레임에 적용한다. 시간은 30 fps와 강의자료 28쪽의 약 **100·200·330 ms** 표기를 따랐다. L4는 고속·외란 조건이다.

| 지연 (프레임) | 시간 (약 ms) | 기본 점수 | 기본 진행도 (%) | 기본 이탈 지표 (%) | L4 점수 | L4 진행도 (%) | L4 이탈 지표 (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 89.29 | 100.0 | 0.0 | 87.51 | 100.0 | 0.0 |
| 3 | 100 | 89.26 | 100.0 | 0.0 | 24.50 | 53.4 | 100.0 |
| 6 | 200 | 42.55 | 73.3 | 66.7 | 18.35 | 42.9 | 100.0 |
| 10 | 330 | 5.24 | 12.4 | 100.0 | — | — | — |

- **기본 조건**은 3프레임까지 점수가 **0.03점**만 줄었고 진행도 100%를 유지했다. 6프레임에서 지연 0 대비 **46.74점** 떨어졌으며, 10프레임에서는 5.24점이었다. 처음 큰 하락을 관찰한 구간은 **3프레임 초과~6프레임 이하**다.
- **L4**는 0→3프레임에서 **63.01점** 하락했다. 처음 큰 하락을 관찰한 구간은 **0프레임 초과~3프레임 이하**다. 1·2프레임을 추가 측정하면 경계를 더 좁힐 수 있다. L4에는 고속과 외란이 함께 적용된다.
- 강의자료 28쪽의 교수 PC와 동일하게 기록된 7개 조건에서 점수의 절댓값 차이는 최대 **0.05점**이었다. 지연을 바꾼 주행에서 CPU 추론 p50은 **1.8603–1.8681 ms**였고, 큰 점수 하락은 오래된 조향 명령을 적용한 조건에서 나타났다. 이 실험의 지연은 TinyTrack에 주입한 조향 지연이며, 실제 장치의 카메라·전처리·전송·액추에이터 지연은 별도 측정 대상이다.

## 6. 가장 눈에 띈 수치와 확인 방법

기본 조건의 CUDA 주행은 **89.29점**이었고 추론 p99는 **1.4603 ms**, 최대는 **218.7965 ms**였다. 최대 추론 시간은 30 fps 기준 약 **6.6프레임**에 해당한다. 점수에 미치는 영향은 긴 지연이 나온 시점과 빈도, 그리고 그 지연이 실제 조향 적용에 반영됐는지에 따라 달라진다.

GPU 첫 실행 준비나 실행 중 스케줄링으로 긴 지연이 발생했을 가능성이 있다. 이를 확인하려면 첫 프레임부터 프레임별 추론 시간과 조향 적용 시각을 함께 기록하고, 워밍업 유무를 바꿔 동일 조건을 반복한다. 현재 집계값으로는 최대 지연의 발생 위치와 빈도를 알 수 없다.

## 실행 명령

실습용 Orin에서 모델이 `~/team`에 있고 실습 스크립트가 설치된 상태로 실행한다. 결과 원본은 실습 스크립트가 기록한 `~/results.csv`다.

```bash
cd ~/team
lab_dir=/opt/ku_lab/lab

cat /var/lib/nvpmodel/status
cat /sys/devices/system/cpu/online

python3 "$lab_dir/lab_latency.py" base_pilotnet_dr.onnx --threads 1 2 4 8
python3 "$lab_dir/lab_latency.py" base_pilotnet_dr.onnx --ep cuda
python3 "$lab_dir/lab_latency.py" base_pilotnet_dr.onnx --ep trt --fp16
python3 "$lab_dir/lab_latency.py" base_pilotnet_dr_int8_qdq.onnx

bench_trt.sh base_pilotnet_dr.onnx fp16
bench_trt.sh base_pilotnet_dr_int8_qdq.onnx int8

python3 "$lab_dir/lab_drive.py" base_pilotnet_dr.onnx
python3 "$lab_dir/lab_drive.py" base_pilotnet_dr_int8_qdq.onnx
python3 "$lab_dir/lab_drive.py" base_pilotnet_dr.onnx --ep cuda
python3 "$lab_dir/lab_drive.py" ppo_bc12.onnx --level L2

for frames in 0 3 6 10; do
  python3 "$lab_dir/lab_drive.py" base_pilotnet_dr.onnx --delay "$frames"
done
for frames in 0 3 6; do
  python3 "$lab_dir/lab_drive.py" base_pilotnet_dr.onnx --level L4 --delay "$frames"
done

python3 "$lab_dir/lab_drive.py" my_policy_best.onnx --level L3
python3 "$lab_dir/lab_latency.py" my_policy_best.onnx --ep trt --fp16
```

## 참고 자료

- `AI_Application_Week15.pdf` 7–9쪽과 15쪽의 보드·실행 환경, 18–25쪽의 지연 측정·엔진·노트북 비교, 26–30쪽의 지연 예산·개인 정책 평가, 33·64쪽의 결과 공유와 저장소 구성.
- `Orin실습_화면용(1).pdf` 4–9쪽의 전원 모드 확인, 추론·엔진·주행 명령과 조향 지연 실험.
