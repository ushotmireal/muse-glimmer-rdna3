# Muse-Glimmer on two RX 7900 XTX GPUs

Run **Muse-Glimmer 1.5 30B INT4** with vision and a 256K context window on Linux. This project patches llama.cpp for two-way tensor parallelism (TP2), HIP peer-to-peer transfers and RDNA3 verification kernels. It includes an adaptive DFlash-2 server and a fixed 15-token baseline.

[Quick start](#quick-start) · [Test the API](#test-the-api) · [More benchmarks](#more-benchmarks) · [Reproduce the comparison](#reproduce-the-comparison)

## 32K results at a glance

**Adaptive decoding was 19.44% faster on Korean prose.** Generating 512 tokens took 10.89 seconds instead of 13.00. Including prefill, the request took 34.78 seconds instead of 36.89. Both code workloads stayed within 1% of the fixed baseline.

All speeds are **tokens per second**. Prefill processes the input prompt. Decode generates the reply. Higher is faster.

| Workload | Fixed prefill | Adaptive prefill | Fixed decode | Adaptive decode | Decode change |
|---|---:|---:|---:|---:|---:|
| Korean prose | 1,329.62 | 1,328.85 | 39.30 | **46.95** | **+19.44%** |
| C++ with Korean comments | 1,327.85 | 1,322.91 | 122.65 | 123.62 | +0.79% |
| C++ without Korean comments | 1,327.96 | 1,324.75 | 131.56 | 130.37 | −0.91% |

Each row averages two runs per build on one prompt. We used 31,744 input tokens, 512 output tokens, no prompt reuse, temperature 0 and seed 42. We supplied the answer header so the model started writing the visible reply immediately.

The prose outputs diverged after 300 and 368 tokens. In a separate **192-token check with identical output**, decode improved from 43.36 to 49.35 tokens/s (+13.82%). These small samples measure throughput. We did not evaluate answer quality.

[Raw timings and hashes](bench/results.csv) · [Detailed experiment notes in Korean](docs/benchmarks.md)

## Quick start

### 1. Check the host

We tested Ubuntu 24.04 LTS, ROCm 10.0 and **two 24 GiB RX 7900 XTX cards** (`gfx1100`). The three model files total **19.23 GB**. Leave additional space for the source and build directories.

Start with a working ROCm development installation, including HIP, Clang and hipBLAS. The following Ubuntu commands install the other build and benchmark tools. Run the build and server as a regular user with access to both GPUs.

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build curl python3 libssl-dev
git clone https://github.com/ushotmireal/muse-glimmer-rdna3.git
cd muse-glimmer-rdna3

# Change this to your ROCm installation prefix if it differs.
export ROCM_PATH=/opt/rocm/core-10.0
export PATH="$ROCM_PATH/bin:$PATH"
export MODEL_DIR="$PWD/models"

rocminfo | grep -E 'Name:[[:space:]]+gfx1100'
test -x "$ROCM_PATH/lib/llvm/bin/clang" && echo 'ROCm compiler found'
```

Check that both cards appear and the compiler check succeeds. Keep this terminal open for the remaining setup steps. If you reopen it, return to the repository root and repeat the exports.

### 2. Download and verify the model

The server needs the main model, the DFlash-2 draft model and the vision projector. This block downloads only those files from the [pinned Hugging Face revision](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). It skips existing files and resumes partial downloads.

```bash
(
  set -eu
  mkdir -p "$MODEL_DIR"
  base=https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve
  revision=916bf4e6737f6e99751310a7d4c569f21da516aa
  manifest="$PWD/models.sha256"
  cd "$MODEL_DIR"
  while read -r checksum file; do
    if [ ! -f "$file" ]; then
      curl -fL --retry 3 -C - -o "$file.part" "$base/$revision/$file"
      mv "$file.part" "$file"
    fi
  done < "$manifest"
  sha256sum -c "$manifest"
)
```

Wait for all three files to pass. If you already have the files, set `MODEL_DIR` to their absolute directory before running the block. If a checksum fails, move the affected file aside and rerun the block.

### 3. Build and start the adaptive server

```bash
bash build.sh adaptive
bash serve.sh adaptive
```

The build script fetches [llama.cpp at 4d5cff2d](https://github.com/ggml-org/llama.cpp/commit/4d5cff2d528bffdcb1e83b7eeda85550221b9f41), applies both patches and verifies the [modified source hashes](patched.sha256). It builds under `work/adaptive/`. If compilation runs out of host memory, retry with `JOBS=2 bash build.sh adaptive`.

Look for **`AD 3/7/15 active period=16`** in the startup log. The command runs in the foreground. Use **Ctrl+C** to stop it.

## Test the API

Open a second terminal on the same machine. Once the model has loaded, the health endpoint should return `{"status":"ok"}`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

Send a streaming chat request. The model can emit reasoning before its answer.

```bash
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "What is tensor parallelism? Answer in one sentence."}],
    "temperature": 0,
    "max_tokens": 1024,
    "stream": true
  }'
```

| Client setting | Value |
|---|---|
| OpenAI-compatible base URL | `http://127.0.0.1:8000/v1` |
| Model ID | `Muse-Glimmer-1.5-30B` |
| Listen address | Loopback only, on the server host |
| Alternate port | Start with `PORT=8080 bash serve.sh adaptive` and use the same port in your client and benchmark terminal |

## More benchmarks

### 32K and 128K with fixed-length DFlash-2

This earlier experiment measured **the first 256 tokens of internal reasoning** on English prose and C++ inputs. Both builds used a maximum draft length of 15. The baseline used prefill P2P. The optimized build added decode P2P, 16-token WMMA verification and DFlash-2 graph and candidate selection changes.

| Input | Baseline prefill | Optimized prefill | Baseline decode | Optimized decode |
|---|---:|---:|---:|---:|
| 32K English prose | 1,334.19 | 1,329.63 | 89.10 | **101.28** |
| 32K C++ | 1,325.27 | 1,330.18 | 139.04 | **154.98** |
| 128K English prose | 1,077.18 | 1,074.39 | 112.93 | **125.84** |
| 128K C++ | 1,075.14 | 1,076.75 | 96.43 | **107.67** |

Speeds are in tokens/s. The input lengths were 31,744 and 130,048 tokens. Each baseline ran once and each optimized result averages two runs. The 128K measurements cover fixed-length DFlash-2 only.

**The output phase changes the result.** In a separate 128K test, we appended a three-token answer header and generated 256 tokens of visible text. The optimized fixed build decoded English prose at **57.91 tokens/s** and C++ at **124.92 tokens/s**. Each ran once. The model accepted different numbers of draft tokens during reasoning and answer generation.

### What the server runs

| Setting | Tested configuration |
|---|---|
| GPU placement | TP2, 1:1 split, draft on GPU 0, vision projector on GPU 1 |
| Context and concurrency | 262,144 tokens, one sequence |
| Attention and KV cache | Flash Attention, FP16 keys and values for both models |
| Batch / microbatch | 2,048 / 1,024 |
| GPU core clock | 2,300 MHz cap during tests. The scripts leave clock and power settings unchanged. |

- **[Fixed build](patches/01-tp2-p2p-fixed15.patch)** reuses local copies of mirrored tensors and checks whether both GPUs can access each other before using HIP peer transfers. PCIe topology can affect this path.
- **[Adaptive build](patches/02-adaptive-rdna3.patch)** starts each request at 15 draft tokens. Every 16 verification rounds it uses acceptance counts and median timing to estimate throughput at 3, 7 and 15 tokens. Including the previous token gives verification widths of 4, 8 and 16. The RDNA3 kernels use WMMA for Q4_K weights and Q8_1 activations.
- **Observed behavior** on both Korean prose runs was a switch from 15 to 3 after 32 rounds. Both commented C++ runs stayed at 15. Use `AD_TRACE=1 bash serve.sh adaptive` to inspect decisions on your own prompts.

## Reproduce the comparison

**No GPU needed for the saved results.** Run `python3 bench/summary.py` from the repository root to summarize [the measured runs](bench/results.csv).

For fresh measurements, use the two terminals above. Keep only one server running at a time. The argument to `bench/run.py` labels the results. The running server determines which build you actually test.

1. With the adaptive server running, run the following in the second terminal from the repository root. Preparation downloads [Korean prose](https://ko.wikisource.org/wiki/무정) and [C++ source](https://github.com/ggml-org/llama.cpp/tree/718f7b4175bf8b6af6f5eac09fee10754b3ecddd/common) and creates local token files.

   ```bash
   python3 bench/prepare.py
   python3 bench/run.py adaptive > work/adaptive.csv
   python3 bench/run.py adaptive --equal > work/adaptive-short.csv
   ```

2. Stop the adaptive server with Ctrl+C in the first terminal, then build and run the fixed baseline.

   ```bash
   bash build.sh fixed
   bash serve.sh fixed
   ```

3. Once the fixed server is ready, reuse the same inputs in the second terminal.

   ```bash
   python3 bench/run.py fixed > work/fixed.csv
   python3 bench/run.py fixed --equal > work/fixed-short.csv
   python3 bench/summary.py work/fixed.csv work/adaptive.csv work/fixed-short.csv work/adaptive-short.csv
   ```

The runner warms up with 3,072 tokens. Warm-up text and request order can differ from the original experiment. Compare the input hashes before comparing results. The `--equal` option runs the shorter 192-token control. Check the reported output hash match to see whether the responses were identical.

## Optional service and attribution

For automatic startup, adapt the [systemd unit example](docs/muse-glimmer.service.example) to your user, GPU groups, checkout, model directory and ROCm path. Test the foreground server first.

The patches include portions of [llama.cpp](https://github.com/ggml-org/llama.cpp). See the [upstream MIT license and copyright notice](LICENSE.llama.cpp). Model weights and benchmark source texts are obtained separately.
