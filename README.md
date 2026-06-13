# Large Models for Small Devices — Edge AI Deployment (Empirical Study)

Reference code and result tables for the paper's empirical study on compressing small
instruction-tuned LLMs and evaluating them on **GPU, CPU, and Raspberry Pi** for
question answering. This is a **minimal review copy**: it contains the consolidated
result tables behind the paper plus a minimal inference client. Model weights, third-party
tool clones, the full pruning/quantization pipeline, the evaluation/scoring harness, and
per-sample raw logs are omitted for brevity and are available from the authors on request.

## Method

Three compression levers are studied and benchmarked on real hardware:
1. **Structured pruning** — DepGraph-based MLP-width pruning at 1/3/5/7(/10)% targets.
2. **LoRA recovery** — short low-rank fine-tuning to recover pruning loss.
3. **GGUF quantization** — `Q4_K_M` (edge target) with `Q5_K_M`/`Q6_K`/`Q8_0` ablations, via `llama.cpp`.

## Models

| Model | Params |
|-------|--------|
| Qwen2.5-1.5B-Instruct | 1.5B |
| Qwen3.5-0.8B | 0.8B |
| Gemma-3-1B-IT | 1.0B |
| TinyLlama-1.1B-Chat | 1.1B |

## Datasets (100 samples each, fixed prompts)

- **SQuAD** — F1 / EM
- **BoolQ** — strict and *parsed* accuracy (parsed = accuracy over format-parseable outputs)
- **NQ-open** — F1 / EM / Contained

## Hardware

- **GPU** — NVIDIA RTX 4070 Laptop (8 GB)
- **CPU** — AMD Ryzen 9 7940HS
- **Edge** — Raspberry Pi 4B (quad-core Arm Cortex-A72), `llama.cpp` `llama-server`

## Repository contents

```
QA models/
  llama_runner.py                               minimal llama.cpp HTTP client
  pi_results/pi_quantized_results.csv           Raspberry Pi quantized-model benchmark

Quantization_Experiments/results/quantization_summary.csv   GPU/CPU quantization results
<Model>_Method_Screening/results/*_method_screening_summary.csv   pruning results (GPU)
<Model>_Recovery/results/*_recovery_summary.csv                   LoRA-recovery results
<Model>_CPU_All_Current/ , <Model>_Consolidated_Results/          CPU baseline/pruned results
```
(`<Model>` ∈ Gemma, Qwen35, TinyLlama.)

## Results

The numbers in the paper's tables are drawn directly from the CSV/XLSX files above:

- **Raspberry Pi benchmark** — `QA models/pi_results/pi_quantized_results.csv`
- **Quantization (GPU/CPU)** — `Quantization_Experiments/results/quantization_summary.csv`
- **Pruning + LoRA (GPU/CPU)** — the per-model `*_method_screening_summary.csv`,
  `*_recovery_summary.csv`, and `*_cpu_all_current_summary.csv`

### Headline observations

- `Q4_K_M` is the practical edge target; larger quants rarely justify their size on-device.
- Small models are fragile to structured pruning; LoRA recovery is **task-selective**, not a blanket restore.
- A deployment-pipeline effect: pruned models can become **larger and slower after quantization**
  (MLP dimensions fall out of k-quant block alignment), and Raspberry-Pi latency is ~2 orders of
  magnitude above GPU.

## Not included (available on request)

Model weights (`*.gguf`, `*.safetensors`, HF checkpoints), third-party clones (`llama.cpp`,
`wanda`, `Torch-Pruning`, `FLAP`, `LLM-Pruner`, `SliceGPT`), the full pruning/quantization
pipeline, the dataset evaluation and scoring/parsing harness, and per-sample raw logs
(`*_debug.jsonl`, server/terminal logs).

---
*Minimal reference copy provided for peer review.*
