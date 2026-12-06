# Characterizing KV-Cache Performance in Large Language Model Inference

**Context Length, Attention Architecture, and GPU Memory Residency**

## Overview

This repository provides the experimental code, measurements, and reproducibility materials for a systematic characterization of key-value (KV) caching in autoregressive Large Language Model (LLM) inference.

The study investigates how prompt context length and attention architecture influence inference latency, generation throughput, KV-cache storage requirements, and GPU memory residency.

Experiments compare KV-cache-enabled and cache-disabled inference using two open-weight, approximately 3-billion-parameter models on a single NVIDIA RTX 4080 Laptop GPU.

## Research Questions

1. How does prompt context length affect the performance benefit of KV caching?
2. How do different numbers of attention KV heads influence theoretical KV-cache storage?
3. How do caching strategies influence PyTorch allocated and reserved GPU memory?
4. How consistent are caching performance improvements across repeated inference measurements?

## Experimental Models

| Characteristic | Qwen2.5-3B | SmolLM3-3B |
|---|---:|---:|
| Model ID | Qwen/Qwen2.5-3B | HuggingFaceTB/SmolLM3-3B |
| Transformer layers | 36 | 36 |
| Query attention heads | 16 | 16 |
| Key/value attention heads | 2 | 4 |
| Head dimension | 128 | 128 |
| Precision | FP16 | FP16 |
| Theoretical KV storage/token | 36 KiB | 72 KiB |

The models differ in their key/value head counts, resulting in a twofold difference in theoretical KV-cache storage per token.

## Graphical Abstract

![Graphical abstract](figures/Graphical_Abstract_Edited.png)

## KV-Cache Memory Model

For a conventional full-length, nonquantized KV cache, theoretical storage is:

M_KV = 2 × L × B × H_KV × d_h × T × b

Where:

- L: number of transformer layers
- B: batch size
- H_KV: number of key/value heads
- d_h: attention head dimension
- T: number of cached tokens
- b: bytes per element

For batch size 1 and FP16 precision, Qwen2.5-3B requires 36 KiB per cached token, while SmolLM3-3B requires 72 KiB.

This theoretical quantity is distinct from overall GPU memory allocation and PyTorch's caching allocator reservation.

## Experimental Environment

- **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU
- **Physical GPU memory:** 11.9937 GiB
- **Python:** 3.14.4
- **PyTorch:** 2.14.0+cu132
- **Transformers:** 5.16.1
- **CUDA runtime:** 13.2
- **Inference precision:** FP16
- **Batch size:** 1
- **Random seed:** 42

The original environment metadata is retained with each experimental dataset.

## Experimental Design

### Experiment 1 — Context-Length Sweep

Prompt lengths: 128, 256, 512, 1024, and 2048 tokens.

For each model and context length:

- KV cache enabled versus disabled
- 128 generated tokens
- Three measured runs per cache condition
- Two warmup runs
- 60-second cooldown intervals
- GPU telemetry sampled at one-second intervals

### Experiment 2 — Confirmatory Measurements

A separate experiment was performed at 2048 input tokens with 30 paired comparisons per model.

Each model therefore contributes 60 measured inference runs, with 128 generated tokens per run, three warmup runs, and 60-second cooldown intervals.

## Main Results

### Context-Length Speedup

Mean paired speedup, defined as cache-disabled runtime divided by cache-enabled runtime:

| Context tokens | Qwen2.5-3B | SmolLM3-3B |
|---:|---:|---:|
| 128 | 1.337× | 1.278× |
| 256 | 1.687× | 1.728× |
| 512 | 2.607× | 2.648× |
| 1024 | 4.343× | 4.653× |
| 2048 | 8.314× | 8.619× |

Each entry is based on three paired comparisons.

### Confirmatory Results at 2048 Tokens

| Metric | Qwen2.5-3B | SmolLM3-3B |
|---|---:|---:|
| Mean runtime, cache OFF | 30.470537 s | 30.702897 s |
| Mean runtime, cache ON | 3.761957 s | 3.608571 s |
| Mean paired speedup | 8.101147× | 8.510722× |
| Runtime reduction | 87.65% | 88.25% |
| Number of pairs | 30 | 30 |

Two-sided paired t-tests indicate statistically significant runtime differences for both models:

- Qwen2.5-3B: p = 1.7863 × 10^-73
- SmolLM3-3B: p = 2.8081 × 10^-79

Two-sided Wilcoxon signed-rank tests also produce p = 1.8626 × 10^-9 for both confirmatory datasets.

![Speedup](figures/fig1_context_speedup.png)

## GPU Memory Findings

The experiments record:

- Baseline allocated and reserved GPU memory
- Peak allocated and reserved GPU memory
- Incremental peak allocation
- Physical GPU memory usage
- GPU utilization, temperature, clock frequencies, and power telemetry

The measurements demonstrate that physical VRAM usage, PyTorch allocated memory, and PyTorch reserved memory must be interpreted separately.

Theoretical KV-cache storage is not equivalent to total GPU memory consumption.

![Runtime](figures/fig2_runtime_by_context.png)

## Data Validation

The experimental data underwent independent consistency checks:

- 180 raw measured runs reconciled with 90 paired records
- 90 paired speedup calculations verified
- Two confirmatory paired t-tests reproduced
- All four summary CSV files passed sample-count and primary mean-value consistency checks

These checks establish internal numerical consistency. Complete software reproducibility on an independent machine remains a separate objective.

## Repository Organization

- `experiments/context_sweep/`: Original context-length experiments
- `experiments/confirmatory_30runs/`: Original 30-pair confirmatory experiments
- `results/qwen/`: Qwen measurements and environment metadata
- `results/smollm/`: SmolLM measurements and environment metadata
- `figures/`: Reproducible visualizations
- `docs/`: Methodology and reproducibility documentation

## Limitations

The experiments were conducted on one GPU architecture, with batch size 1, fixed generated-token count, two model configurations, and controlled prompt workloads.

Differences between the models cannot be attributed exclusively to the number of KV heads because the models also differ in learned parameters and implementation characteristics.

Results should not be generalized directly to other GPU systems, inference engines, batching strategies, quantization configurations, or real-world request distributions.

## Reproducibility

Instructions for setting up the experimental environment, executing the Qwen2.5-3B and SmolLM3-3B benchmarks, and interpreting the published datasets are provided in [Reproducibility Instructions](docs/reproducibility.md).

The original experiments were conducted using FP16 precision on an NVIDIA RTX 4080 Laptop GPU with Python 3.14.4, PyTorch 2.14.0+cu132, and Transformers 5.16.1.

The repository retains the original benchmark scripts, run-level measurements, GPU telemetry, paired results, statistical summaries, and environment metadata.

## Automated Experimental Validation

The repository includes an automated validation script that checks the integrity and numerical consistency of the published experimental datasets.

```bash
python3 scripts/validate_results.py
```

The validator checks 180 raw measurements, 90 paired comparisons, reported speedup calculations, summary statistics, and confirmatory paired t-tests.

The archived datasets passed all implemented checks with zero validation errors.

The validation runs without requiring GPU access or model downloads.

## Research Status

This repository documents the experimental characterization study. Subsequent investigations of allocator-constrained cache feasibility, cache offloading, quantization strategies, and adaptive inference controllers are separate research extensions.

## Published Research Article

The experiments in this repository support the following peer-reviewed publication:

Bsoul, A. A. R. K., & Alshboul, Y. (2026). Characterizing KV-cache performance in large language model inference: Context length, attention architecture, and GPU memory residency. *Journal of Low Power Electronics and Applications, 16*(4), Article 52. https://doi.org/10.3390/jlpea16040052

**Publication date:** November 3, 2026

**Publisher:** MDPI

**Full article:** https://www.mdpi.com/2079-9268/16/4/52

This repository currently provides the Qwen2.5-3B and SmolLM3-3B experimental components of the published study.

## Acknowledgments

Experiments were conducted using open-weight language models and the PyTorch and Hugging Face software ecosystems.
