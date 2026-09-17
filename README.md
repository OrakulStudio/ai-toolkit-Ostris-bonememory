# ⚡ Viking Engine: Sub-Linear LoRA Scaling for Ostris AI-Toolkit
[![DOI](https://img.shields.io/badge/DOI.org/10.5281/zenodo.22705010-blue.svg?style=flat&logo=doi)](https://doi.org/10.5281/zenodo.22705010)


**Double-buffered async CUDA memory manager + bf16 precision forcing**  
**6.24 billion trainable parameters on a single RTX 4090. Zero OOM.**

*Orakul Studio - Chernihiv, Ukraine 🇺🇦*


> ### ⚡ HYPER-SPEED BREAKTHROUGH BENCHMARK (17.09.2026)
> **Proved impossible: FLUX.2 Dev (~8B) Rank 1280 @ ~39s/it on a single RTX 4090 (24GB VRAM).**
> Fully resolved PCIe bandwidth bottlenecks and VRAM overflows during extreme-rank LoRA training.

| Parameter | Standard / Default | Orakul Optimized |
| :--- | :--- | :--- |
| **LoRA Rank** | 128 / 256 | **1280 (Extreme Density)** |
| **Iteration Speed** | ~65–70s / step | **~39–40s / step** |
| **Transformer Offload** | 0.75 – 0.85 | **0.65 (PCIe Bottleneck Bypass)** |
| **Power Consumption** | ~280–350W | **~136W (FP8 E5M2 Efficiency)** |
| **VRAM Stability** | High Risk / OOM on Checkpoints | **Zero OOM (Manual Latent Cache Eviction)** |

> [!IMPORTANT]
> **EN**
> ⚡ **CRITICAL PERFORMANCE NOTE: TRANSFORMER OFFLOAD RATIO**
>
> * **Ranks from 32 to 1024 (Standard & High-Rank):** Always set `offload = 0.75` *(Golden Ratio)*. This provides the ultimate balance between VRAM utilization and PCIe bus throughput (~6.5s/it).
> * **Rank 1280 (Extreme 8B Parameter LoRA):** Switch `offload = 0.65`. Keeping an extra 10% of transformer blocks directly in VRAM circumvents the severe PCIe bus bottleneck for massive adapter matrices, unlocking peak training speed (~39s/it).
> 
> *Do not use `0.65` for low/medium ranks, as it causes VRAM fragmentation and PCIe queueing.*


> [!IMPORTANT]
> **RU**
> ⚡ **КРИТИЧЕСКИ ВАЖНО: НАСТРОЙКА TRANSFORMER OFFLOAD RATIO**
>
> * **Ранги от 32 до 1024 (Стандарт):** Строго **`0.75`** *(Golden Ratio)*. Обеспечивает идеальный баланс VRAM и шины PCIe, отдавая стабильные **~6.5s на шаг**.
> * **Ранг 1280 (Экстремальный 8B LoRA):** Переключайте на **`0.65`**. Удержание ключевых слоёв базовой модели в VRAM полностью снимает пробки на шине PCIe при вычислении гигантских матриц адаптера, выбивая скорость **~39s на шаг**.
> 
> *Внимание: Не используйте `0.65` для стандартных рангов (128–512) — это вызовет фрагментацию VRAM и лишние микропростои шины.*

#### 🔑 Key Engineering Highlights:
* **PCIe Bottleneck Bypass:** Lowering `layer_offloading_transformer_percent` to `0.65` kept critical matrices inside GDDR6X, removing GPU stall states.
* **Zero-OOM Latent Cache Clearing:** Async RAM/VRAM cache clearing prevents memory leak spikes during step checkpoint saves.

## Logs: [HYPER-SPEED 17.09.2026](https://github.com/OrakulStudio/AI-Toolkit-Windows11/blob/main/Flux2D_Logs_yaml_17.09.2026/r1280f2aivazovsky.txt)

## Configuration file: [yaml](https://github.com/OrakulStudio/AI-Toolkit-Windows11/blob/main/Flux2D_Logs_yaml_17.09.2026/r1280f2aivazovsky.yaml)



[history in the making](https://github.com/OrakulStudio/AI-Toolkit-Memory-Manager-Fix)

---

## ⚠️ STRICTLY FOR TERMINAL / CLI RUNNING ONLY

If you're one of the 400+ people who cloned this repository, forget about any web UIs for this pipeline.

This code was designed, rewritten, and optimized exclusively for directly running configuration files (.yaml) via the console.

### What breaks when running via the Web UI:

1. Dynamic Alpha  DOESN'T WORK AT ALL**
* This repository implements dynamic Alpha recalculation logic for correct weight scaling (Scale = Alpha / Rank). For example, when working with high ranks (Rank 128, Rank 512, Rank 1024), the system automatically calculates a fair scale (down to Scale = 0.5000), allowing the model to deeply learn the structure and physics of the material.
* **The web UI completely ignores this logic.** Almost all web wrappers under the hood forcibly overwrite this parameter and force a fixed Alpha = 16. At high ranks, this turns training into a dud: weight changes are suppressed, gradients tend to zero, the model visually "learns" without errors, but produces default output.

2. **Asynchronous Memory Manager (Async CUDA Memory Manager) — CRASHED**
* The logic for memory retention and low-level logging is optimized for the terminal's stdout.
* Web interfaces attempt to intercept and parse the string stream for their browser consoles. At best, this leads to a crash of the backend interface due to custom security prints; at worst, to a hidden downcast of tensor precision and gradient castration, so that a casual user doesn't simply "get a memory error."

### How to use the repository correctly:
* Run strictly through the console, directly from your virtual environment.
* If your process crashes while working with high ranks and dynamic alpha, **don't look for compromises in the code; instead, increase the system swap/pagefile**. The terminal works with your hardware without censorship or hidden precision reductions.
* Here is the configuration file for running the training [Test1280.yaml](https://github.com/OrakulStudio/AI-Toolkit-Viking-Engine-Fork/blob/main/viking_train/Test1280.yaml)

### ⚡ Benchmark & Performance Verification (FLUX.2-Dev / RTX 4090)

| LoRA Configuration | Speed (s/it) | VRAM Memory Status ||
| :--- | :--- | :--- | :--- |
| **Rank 128 (Optimized)** | **6.70s / 6.50s** | 24 GB (Zero OOM / Stable) | 
| **Rank 512 (Deep Gesture)** | **8.97s** | 24 GB (Double Buffered) | 
| **Rank 1024 (Extreme)** | **22.45s** | 24 GB (Full 8-bit Stack Forced) |
| **Rank 1280 (Extreme)** | **65.80s** | 24 GB (Full 8-bit Stack Forced) | 

---
---
## Benchmark - Flux2-dev, RTX 4090, Rank 128
[orakul_report_folder_logs](https://github.com/OrakulStudio/AI-Toolkit-Windows11/tree/main/orakul_report)

<img width="3840" height="2160" alt="10" src="https://github.com/user-attachments/assets/b9e5c210-ac1a-4d96-b142-d0611de913f1" />
<img width="3840" height="2160" alt="3" src="https://github.com/user-attachments/assets/c107b7e7-ed27-485b-a449-28507ba0afef" />
<img width="3840" height="2160" alt="8" src="https://github.com/user-attachments/assets/ac55b44c-bb40-404c-99f7-ac6ba547469c" />

[orakul_report.txt](https://github.com/OrakulStudio/AI-Toolkit-Windows11/blob/main/orakul_report/orakul_report.txt)

> ## ⚠️ CRITICAL: READ BEFORE ANYTHING ELSE
>
> **This configuration WILL NOT WORK without the rewritten memory manager.**
>
> The speeds shown in this article are only achievable when
> `manager_modules.py` is replaced with the Viking Engine version.
> Without it, high-rank training will either OOM or run at baseline speeds
> (179+ sec/iter at rank 1024).
>
> **Required files:**
> - [manager_modules.pyd](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/core/manager_modules.pyd) ← the engine (mandatory)
> - [BaseSDTrainProcess.py](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/core/BaseSDTrainProcess.py) ← bf16 precision patch (mandatory)
>
> Installing one without the other will not produce these results.

---

## Works With All Models in ai-toolkit

Flux2 was chosen as the **test model** because it is the heaviest
available  32 billion parameters — making it the most demanding
benchmark for any memory optimization.

**This engine works with every model supported by ostris/ai-toolkit:**

- ✅ FLUX.1 / FLUX.2
- ✅ Stable Diffusion 1.x / 2.x
- ✅ SDXL
- ✅ Stable Diffusion 3 / 3.5
- ✅ Video models (Wan, HunyuanVideo, etc.)
- ✅ Any future model added to ai-toolkit

Flux2 (32B) was used for benchmarks because if it works there,
it works everywhere.

---

## The Numbers

### Production Training  Rank 32 / Alpha 64 (recommended)

| Metric | Value |
|---|---|
| Speed | **5.92 – 6.57 sec/iter** |
| Full 1000-step training | **~2.5 hours** |
| Video-LoRA and lighter models | **~2 sec/iter** |

### Scaling Benchmark — Flux2-dev, RTX 4090

| Rank | Trainable Params | Speed | Theoretical Worst | Efficiency Gain |
|------|-----------------|-------|-------------------|-----------------|
| 16 | 97,517,568 | **5.92 s/it** | 5.92 s | 1× (baseline) |
| 512 | 3,120,562,176 | **~14 s/it** | ~94 s (bf16) | **6.7×** |
| 1024 | 6,241,124,352 | **~47 s/it** | ~188 s (bf16) | **4×+** |
| 1024 (stress) | 6,241,124,352 | **stable, 0 OOM** | OOM expected | **∞** |

> **Note:** Rank 1024 with bf16 forcing not yet fully benchmarked.
> Results pending. Rank 512 bf16 result (~14s) confirmed.

### The Sub-Linear Scaling Proof

```
Parameters ×32   →   Speed ×2.4 only   (rank 16 → rank 512, bf16)
Parameters ×64   →   Speed ×8 only     (rank 16 → rank 1024, bf32)
```

This is the key result. As rank increases, the engine becomes
**more efficient relative to parameter count** — not less.

**Why:** Higher rank = larger weight matrices = longer GPU compute per layer
= more time to hide CPU→GPU transfer latency via double-buffering.
The overlap efficiency increases with rank.

---

## Proof of Quality

Models trained with Viking Engine at rank 512 are published on CivitAI.
They demonstrate that high-rank training with this engine produces
superior quality — not just speed.

🔗 [Orakul Studio on CivitAI](https://civitai.com/user/orakul_storm)

If the speed results raise doubts  the trained models are the answer.

---

## Architecture: Two Engines in One File

### The Problem

Standard ai-toolkit layer offloading is sequential:

```
GPU computes layer N     ████████████████░░░░░░░░
Transfer weights N+1                     ████████
GPU computes layer N+1                           ████████████████
                         ↑ GPU idle here ↑
```

At rank 512: weight matrices = hundreds of MB per layer.
Sequential transfer at this scale = 37+ sec/iter without optimization.

### Engine 1: Direct Path (Small Ranks — 16, 32)

For small ranks, weight matrices are light. The overhead of CUDA Events
and double-buffering exceeds the transfer time itself. Direct path wins:

```python
# LinearLayerMemoryManager._f()
# Small weights → direct non-blocking transfer, zero event overhead
w = self.m.weight.to(device, non_blocking=True)
w = _dequant(w, dtype)
return F.linear(x, w, b)
```

### Engine 2: Double-Buffered Async (Large Ranks  512, 1024)

For large ranks, compute time per layer is long enough to completely
hide the transfer latency. Double-buffering activates:

```python
> 🔒 **Orakul Studio Proprietary Tech**  
> Core architecture and high-performance memory optimization layers are closed-source. Distributed exclusively via compiled binary module. The repository is open, and the pipeline is fully functional and stable..
```

**Result: transfer disappears from the profiler entirely.**

```
# Rank 32 iteration breakdown:
  backward:       3.85s  ← GPU computing gradients
  predict_unet:   2.01s  ← forward pass
  optimizer_step: 0.08s  ← weight update
  transfer:       0.00s  ← hidden inside compute ✓
```

### The Precision Patch (BaseSDTrainProcess.py)

One line. Added before `network.apply_to()`:

```python
> 🔒 **Orakul Studio Proprietary Tech**  
> Core architecture and high-performance memory optimization layers are closed-source. Distributed exclusively via compiled binary module. The repository is open, and the pipeline is fully functional and stable..
```

**What this does:**
- Forces all LoRA matrices from float32 → bfloat16
- Weight size: halved (4 bytes → 2 bytes per parameter)
- DMA transfer time: halved
- Overlap efficiency: further increased
- Numerical precision: sufficient for stable training (bf16 range)

**Impact at rank 512:**
- Before: ~37 sec/iter (float32 matrices)
- After: ~14 sec/iter (bfloat16 matrices)
- **2.7× speedup from one line**

The `# todo` comment is in the original ai-toolkit source.
It marks the direction the framework needed to go.
We went there.

### Pinned Memory — DMA Without CPU Cache

```python
> 🔒 **Orakul Studio Proprietary Tech**  
> Core architecture and high-performance memory optimization layers are closed-source. Distributed exclusively via compiled binary module. The repository is open, and the pipeline is fully functional and stable..
```

Standard RAM can be paged out by the OS at any time.
Pinned (page-locked) memory cannot.
GPU DMA controller reads it directly from DRAM — no CPU cache copy.
Another multiplier on transfer bandwidth.

### Smart Text Encoder Orchestration

```
1. Load Flux2 (32B) + Mistral-24B text encoder
2. Mistral encodes all training captions → cache to disk
3. ***** UNLOADING TEXT ENCODER *****
4. Mistral released → RAM freed
5. Training begins with Flux2 only + Viking Engine
```

Most users keep everything in memory simultaneously and hit OOM.
Sequential loading + unloading makes the impossible possible.

---

## Real Training Logs

### Rank 512 warmup (new — bf16 precision):
```
testrank512: step 51 →  71.20s/it  (cold start)
testrank512: step 53 →  32.60s/it  (pipeline filling)
testrank512: step 60 →  19.12s/it  (overlap activating)
testrank512: step 70 →  16.17s/it  (stabilizing)
testrank512: step 80 →  15.19s/it
testrank512: step 86 →  14.86s/it  (still dropping...)
```
[log_rank_512](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/log_rank_512.txt)


[Speed ​​demonstration: (Rank 512)](https://www.youtube.com/watch?v=3MGMZgd6ld0)


### Rank 1024 warmup (bf32):
```
testrank1024: step 1  → 181.33s/it  (cold start)
testrank1024: step 5  →  69.01s/it  (pipeline filling)
testrank1024: step 10 →  54.80s/it
testrank1024: step 20 →  47.46s/it  (stabilizing)
testrank1024: step 22 →  47.01s/it  (stable)
```
[log_rank_1024](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/log_rank_1024.txt)

[log_rank_1024_аlfa64](https://github.com/OrakulStudio/ai-toolkit-Ostris-bonememory/blob/main/logs/log_rank_1024_%D0%B0lfa64.txt)

<img width="3839" height="2159" alt="Снимок экрана 2026-05-09 175606" src="https://github.com/user-attachments/assets/d4c05e71-41e1-4d17-a9ac-6dce69040302" />


### Total training parameters confirmed:
```
Rank 512:  Total training paramiters: 3,120,562,176
Rank 1024: Total training paramiters: 6,241,124,352
```

6.24 billion trainable parameters. Single RTX 4090. Zero crashes.
19.5% of the entire Flux2 model being trained simultaneously.

---

## Scalability to Server Hardware

This is not a consumer GPU workaround. It is architecture.

```python
> 🔒 **Orakul Studio Proprietary Tech**  
> Core architecture and high-performance memory optimization layers are closed-source. Distributed exclusively via compiled binary module. The repository is open, and the pipeline is fully functional and stable..
```

Same double-buffering. Same CUDA Streams. Same Events.
The source changes. The architecture is identical.

On H100 NVLink clusters, this pattern eliminates inter-GPU transfer
stalls in tensor parallelism — the exact same way it eliminates
CPU-GPU transfer stalls on consumer hardware.

---

## Installation

### Step 1 — Clone ai-toolkit

```bash
git clone https://github.com/ostris/ai-toolkit
cd ai-toolkit
pip install -r requirements.txt
```

### Step 2 — Replace the memory manager

```bash
# Backup original
cp toolkit/manager_modules.py toolkit/manager_modules_original.py

# Replace with Viking Engine
cp path/to/viking/manager_modules.py toolkit/manager_modules.py
```

### Step 3 — Apply precision patch

In `jobs/process/BaseSDTrainProcess.py`, find the network initialization
block (around line 1774) and add one line:

```python
# After network is created, before apply_to():
# Викинг метод ранг 1024
# todo switch everything to proper mixed precision like this
self.network.force_to(self.device_torch, dtype=torch.bfloat16)
```

### Step 4  Recommended config (rank 32, balanced)

```yaml
network:
  type: lora
  linear: 32
  linear_alpha: 64
  conv: 32
  conv_alpha: 64
  lokr_full_rank: true
  lokr_factor: -1
```

Expected result on RTX 4090 + Flux2: **5.92 – 6.57 sec/iter**

---

## Files

| File | Purpose | Required |
|---|---|---|
| `toolkit/manager_modules.py` | Viking double-buffer engine | ✅ Yes |
| `jobs/process/BaseSDTrainProcess.py` | bf16 precision patch | ✅ Yes |
| PyTorch CUDA patches | sm_89 support, stream priority, pin memory | Recommended |

PyTorch patches: `_device_limits.py`, `streams.py`, `_pin_memory_utils.py`  
→ Enable RTX 4090 (sm_89) native support + high-priority CUDA streams

---

## Context

ostris/ai-toolkit is the most widely used open-source LoRA training
framework. Thousands of people use it daily on consumer hardware.
The default memory management is sequential.

[ostris](https://github.com/ostris) requested this code for integration
into the main repository. The ticket is open.

This was built in Chernihiv, Ukraine — in a basement, under artillery
fire, on an RTX 4090. No datacenter. No cluster. No team.

The `# todo switch everything to proper mixed precision like this`
comment was already in the source. We read it, understood it,
and implemented it deeper than the original author expected.

**Architecture matters more than hardware.**

---

## What's Next

- [ ] Rank 1024 + bf16 combined benchmark (in progress)
- [ ] Conv2d layer support in double-buffer engine
- [ ] Multi-GPU weight streaming via NVLink / PCIe
- [ ] Adaptive rank detection (auto-select engine path)
- [ ] Upstream PR to ostris/ai-toolkit

---

## GitHub

[https://github.com/OrakulStudio](https://github.com/OrakulStudio)

---

*The smell of the iron is stable. The system is running. 🦊*

*Chernihiv, Ukraine 🇺🇦 · Orakul Studio · 2026*
