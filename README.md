# Muse-Glimmer on dual RX 7900 XTX

Experimental llama.cpp patches for Muse-Glimmer 1.5 30B INT4 on two RDNA3 GPUs. Includes tensor parallelism, HIP peer transfers, specialized verification kernels, adaptive DFlash-2 and a fixed-length baseline.

한국어 일반문 32K 실험에서 가변 DFlash-2는 디코딩 속도를 **39.30에서 46.95토큰/초**로 높였다. 코드에서는 두 방식의 차이가 1% 이내였다. 각 입력을 2회 측정한 결과이며, 일반문 출력은 중간부터 달라졌다. 같은 192토큰을 생성한 별도 시험에서는 13.82% 빨라졌다.

[벤치마크 및 한계](docs/benchmarks.md) · [측정 CSV](bench/results.csv) · [고정판 패치](patches/01-tp2-p2p-fixed15.patch) · [가변판 패치](patches/02-adaptive-rdna3.patch)

## 구현

- **TP2** · 출력 가중치와 중간 상태가 이미 초안 GPU에 복제되어 있으면 로컬 텐서를 읽는다. 장치와 레이아웃을 확인한다.
- **P2P** · 두 GPU의 상호 접근 가능 여부를 확인해 프리필과 디코딩의 all-reduce에 직접 전송 경로를 사용한다. PCIe 토폴로지에 따라 사용 가능 여부가 달라진다.
- **RDNA3** · Q4_K × Q8_1 WMMA, 상위 16개 후보 선택, 초안 그래프 복사 절감을 적용한다. 초안 3·7·15개와 직전 토큰을 합쳐 각각 4·8·16열을 검증한다.
- **가변 DFlash-2** · 요청마다 15에서 시작한다. 16회마다 수용 길이와 검증 비용 중앙값을 사용해 예상 출력 처리량을 비교한다. 길이 전환에는 5~8.5%의 이득 기준을 둔다. 단일 시퀀스, 블록 16, 최대 15, 최소 3 이하, p_min 0, 비확률적 초안에서 활성화된다. 새 요청에서는 통계를 초기화한다.

## 빌드와 실행

테스트 환경은 Linux, RX 7900 XTX 24GiB 두 장, ROCm 10.0, gfx1100이다. Git, Bash, CMake, Ninja, ROCm 개발 도구와 Python 3이 필요하다. [llama.cpp 기준 커밋](https://github.com/ggml-org/llama.cpp/commit/4d5cff2d528bffdcb1e83b7eeda85550221b9f41)에 맞춘 실험용 패치다. 다른 버전은 검증하지 않았다.

[모델 리비전](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)에서 [체크섬 목록](models.sha256)의 본체·초안·이미지 인코더 세 파일을 같은 디렉터리에 준비한다. 가중치는 배포하지 않는다.

```bash
git clone https://github.com/ushotmireal/muse-glimmer-rdna3.git
cd muse-glimmer-rdna3
export ROCM_PATH=/opt/rocm/core-10.0
export MODEL_DIR=/srv/models/muse-glimmer
(cd "$MODEL_DIR" && sha256sum -c "$OLDPWD/models.sha256")
bash build.sh adaptive
bash serve.sh adaptive
```

서버는 기본적으로 로컬 127.0.0.1의 8000번 포트에서 실행된다. OpenAI 호환 API는 `/v1`, 상태 확인은 `/health`다. TP2 1대1, 컨텍스트 262,144, FP16 KV, Flash Attention, 배치 2,048, 마이크로배치 1,024, 이미지 인코더와 프롬프트 캐시를 사용한다. 시작 로그의 `AD 3/7/15 active period=16`으로 가변 정책을 확인할 수 있다. `AD_TRACE=1 bash serve.sh adaptive`는 검증 회차를 기록한다. 벤치마크 당시 클럭 상한은 2,300MHz였으며 스크립트는 전력과 클럭을 변경하지 않는다.

고정판은 `bash build.sh fixed`로 빌드한다. 가변판을 종료한 뒤 `bash serve.sh fixed`로 실행한다. 첫 패치만 적용하므로 기존 16열 전용 커널을 사용한다. 가변판은 두 패치를 적용하고 [소스 해시](patched.sha256)를 확인한다. 두 빌드는 각각 별도 work 하위 디렉터리를 사용한다.

[systemd 예시](docs/muse-glimmer.service.example)는 선택 사항이다. 설치 경로, 실행 사용자, GPU 그룹과 모델 디렉터리를 환경에 맞춰야 한다. 모델 접근 권한과 포트 충돌을 먼저 확인한다.

## 벤치마크 재현

저장된 결과는 GPU 없이 `python3 bench/summary.py`로 집계한다. 직접 측정하려면 서버를 실행한 상태에서 두 번째 터미널을 연다. 준비 단계에서 위키문헌과 고정된 llama.cpp 소스를 내려받는다. 원문 변경에 대비해 입력 해시를 확인한다.

```bash
# 고정판 서버가 실행 중일 때
python3 bench/prepare.py
python3 bench/run.py fixed > work/fixed.csv
python3 bench/run.py fixed --equal > work/fixed-short.csv

# 서버를 가변판으로 교체한 뒤
python3 bench/run.py adaptive > work/adaptive.csv
python3 bench/run.py adaptive --equal > work/adaptive-short.csv
python3 bench/summary.py work/fixed*.csv work/adaptive*.csv
```

run.py의 인수는 실행 중인 서버에 붙이는 결과 라벨이다. 실제 설정 변경은 serve.sh에서 한다. 재현 스크립트는 3,072토큰 워밍업 후 측정하며 원래 실험의 워밍업과 요청 순서에 일부 차이가 있다. 검증 당시 입력 세 종류의 토큰 해시는 저장된 결과와 일치했다.

## 출처

패치에는 [llama.cpp](https://github.com/ggml-org/llama.cpp)의 소스 일부가 포함된다. 원본 저작권 표시와 MIT 조건은 [LICENSE.llama.cpp](LICENSE.llama.cpp)에 있다. 모델과 벤치마크 원문은 각각의 원 출처에서 제공한다.
