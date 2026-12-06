# Reproducing the KV-Cache Characterization Experiments

## 1. Research Reference

Bsoul, A. A. R. K., & Alshboul, Y. (2026).
Characterizing KV-cache performance in large language model
inference: Context length, attention architecture, and GPU
memory residency.
Journal of Low Power Electronics and Applications, 16(4), 52.

https://doi.org/10.3390/jlpea16040052

This document describes the experimental environment,
benchmark scripts, datasets, and validation procedure
for the Qwen2.5-3B and SmolLM3-3B experiments.

## 2. Hardware and Software

The original experiments were conducted using:

- GPU: NVIDIA GeForce RTX 4080 Laptop GPU
- Physical GPU memory: 11.9937 GiB
- Python: 3.14.4
- PyTorch: 2.14.0+cu132
- Transformers: 5.16.1
- CUDA runtime: 13.2
- Inference precision: FP16
- Batch size: 1

The original environment metadata is available under:

- results/qwen/context_sweep/
- results/qwen/confirmatory_30runs/
- results/smollm/context_sweep/
- results/smollm/confirmatory_30runs/

Exact runtime reproduction requires a compatible software
environment and GPU configuration. Different hardware
or library builds may produce different timings.

## 3. Models

Qwen2.5-3B:
https://huggingface.co/Qwen/Qwen2.5-3B

SmolLM3-3B:
https://huggingface.co/HuggingFaceTB/SmolLM3-3B

Both experiments use FP16 model weights.

Theoretical KV-cache storage per token:

- Qwen2.5-3B: 36 KiB/token
- SmolLM3-3B: 72 KiB/token

Model downloads require sufficient local storage and
network access. Hugging Face access conditions may apply.

## 4. Obtaining the Repository

git clone \
  https://github.com/raoofbsoul-debug/llm-kv-cache-characterization.git

cd llm-kv-cache-characterization

## 5. Creating a Python Environment

The original experiments used Python 3.14.4.

Create an isolated environment with a compatible
Python interpreter:

python3.14 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

For ordinary reproduction, use the recorded package
versions where compatible builds are available.

Install a CUDA-enabled PyTorch build appropriate for
your NVIDIA driver and platform using the official
installation selector:

https://pytorch.org/get-started/locally/

The original experimental build was:

torch 2.14.0+cu132

The recorded CUDA runtime was:

13.2

Do not assume an arbitrary PyTorch CUDA wheel is identical
to the experimental build.

Install remaining declared dependencies:

python -m pip install -r requirements.txt

Review the benchmark scripts for additional imports
before treating this environment as a complete
reconstruction of the original installation.

## 6. Verify GPU Availability

Run:

nvidia-smi

Then:

python -c "import torch; print(torch.__version__)"
python -c "import torch; print(torch.version.cuda)"
python -c "import torch; print(torch.cuda.is_available())"
python -c "import transformers; print(transformers.__version__)"

Expected original versions:

- PyTorch: 2.14.0+cu132
- PyTorch CUDA runtime: 13.2
- Transformers: 5.16.1

CUDA availability should report True.

Record any deviations from the published environment.

## 7. Experimental Protocol

### 7.1 Context-Length Sweep

Input prompt lengths:

128, 256, 512, 1024, and 2048 tokens.

For each model:

- KV cache enabled and disabled
- 128 generated tokens per measurement
- 3 measured runs per condition and context length
- 2 warmup runs
- 60-second cooldown
- GPU telemetry sampled every 1 second

Expected measured runs:

30 per model.

### 7.2 Confirmatory Experiment

Input prompt length:

2048 tokens.

For each model:

- KV cache enabled and disabled
- 128 generated tokens per measurement
- 30 paired comparisons
- 60 measured runs
- 3 warmup runs
- 60-second cooldown
- GPU telemetry sampled every 1 second

## 8. Executing the Original Scripts

The repository contains four experimental scripts.

The original command-line interfaces and output-path
behavior must be verified against the script source
before rerunning them.

To protect the published CSVs, execute experiments
from a separate working directory.

From the repository root:

REPO_ROOT="$(pwd)"
mkdir -p reproduction_runs/qwen/context_sweep
mkdir -p reproduction_runs/qwen/confirmatory_30runs
mkdir -p reproduction_runs/smollm/context_sweep
mkdir -p reproduction_runs/smollm/confirmatory_30runs

### 8.1 Qwen2.5-3B Context Sweep

cd "$REPO_ROOT/reproduction_runs/qwen/context_sweep"

python "$REPO_ROOT/experiments/context_sweep/qwen3b_kv_context_sweep.py"

### 8.2 SmolLM3-3B Context Sweep

cd "$REPO_ROOT/reproduction_runs/smollm/context_sweep"

python "$REPO_ROOT/experiments/context_sweep/smollm3_3b_context_sweep.py"

### 8.3 Qwen2.5-3B Confirmatory Experiment

cd "$REPO_ROOT/reproduction_runs/qwen/confirmatory_30runs"

python "$REPO_ROOT/experiments/confirmatory_30runs/qwen3b_fp16_2048_30runs.py"

### 8.4 SmolLM3-3B Confirmatory Experiment

cd "$REPO_ROOT/reproduction_runs/smollm/confirmatory_30runs"

python "$REPO_ROOT/experiments/confirmatory_30runs/smollm3_3b_fp16_2048_30runs.py"

Important:

These are direct script-invocation examples, not yet
independently execution-tested commands.

Before running them, confirm that each script accepts
execution without command-line arguments and does not
write outputs to a hardcoded path.

Run one experiment at a time. Avoid simultaneous GPU
workloads that could affect the timing measurements.

## 9. Published Dataset Structure

results/
  qwen/
    context_sweep/
    confirmatory_30runs/
  smollm/
    context_sweep/
    confirmatory_30runs/

Each experiment includes:

- Run-level measurements
- Paired comparisons
- Statistical summary
- GPU telemetry samples
- Original environment metadata

The context-sweep run-level files end in _runs.csv.

The confirmatory run-level files end in _raw.csv.

## 10. Performance Metrics

Mean paired speedup is:

Speedup_i = Cache_OFF_Time_i / Cache_ON_Time_i

Mean paired speedup is the arithmetic mean across
individual paired speedup observations.

The ratio of mean runtimes is a separate quantity
and must not be confused with mean paired speedup.

Generation throughput is reported in tokens/second.

GPU memory measurements distinguish:

- PyTorch allocated memory
- PyTorch reserved memory
- Physical VRAM usage

Reserved memory is not equivalent to KV-cache size.

## 11. Published Confirmatory Results

For the 2048-token experiments:

Qwen2.5-3B:
- Cache OFF mean runtime: 30.470537 s
- Cache ON mean runtime: 3.761957 s
- Mean paired speedup: 8.101147x
- Pairs: 30
- Two-sided paired t-test p-value: 1.786307872575e-73

SmolLM3-3B:
- Cache OFF mean runtime: 30.702897 s
- Cache ON mean runtime: 3.608571 s
- Mean paired speedup: 8.510722x
- Pairs: 30
- Two-sided paired t-test p-value: 2.808105730805e-79

The two-sided Wilcoxon signed-rank p-value
was 1.862645149231e-09 for each confirmatory dataset.

## 12. Data Integrity Checks

The following checks were performed on the archived data:

- 180 raw inference records reconciled with paired data
- 90 paired speedup calculations checked
- 0 paired speedup mismatches
- 0 raw-to-paired runtime mismatches
- Both confirmatory paired t-tests reproduced
- All four summary files passed checks for sample counts
  and primary means

These checks demonstrate numerical consistency of the
archived results. They do not guarantee identical
performance on a different machine.

## 13. Reproducibility Limitations

Performance measurements are sensitive to:

- GPU model and available VRAM
- GPU temperature and power state
- CUDA and PyTorch versions
- Transformers implementation
- Model revisions
- Background GPU activity
- Memory allocator behavior
- Prompt construction and tokenization
- Operating system and NVIDIA driver versions

Where exact model revisions are not recorded in the
released materials, they should not be inferred.

The original experiments do not establish universal
performance improvements across all hardware,
models, or inference frameworks.

## 14. References

Bsoul, A. A. R. K., & Alshboul, Y. (2026).
Characterizing KV-cache performance in large language
model inference: Context length, attention architecture,
and GPU memory residency.
Journal of Low Power Electronics and Applications,
16(4), 52.
https://doi.org/10.3390/jlpea16040052

PyTorch installation:
https://pytorch.org/get-started/locally/

Transformers installation:
https://huggingface.co/docs/transformers/installation
