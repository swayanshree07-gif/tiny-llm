# Test results

**Date:** 2026-12-05

**Headline:** all 145 pytest tests pass (0 failed, 0 skipped). Lint, the report and link checks, 10 `check_*`
scripts, the full demo and `regress.sh` (`RESULT OK`) all pass. One environment issue was fixed (see **Fixed**).

## Environment

| item | value |
|---|---|
| OS / kernel | Ubuntu 24.04.5 LTS, Linux 7.0.0-42-generic, x86-64 |
| CPU / RAM | 13th Gen Intel Core i5-13450HX, 15 GiB RAM |
| GPU / driver | NVIDIA GeForce RTX 5050 Laptop GPU (sm_120, 8 GB, 7.53 GiB usable), driver 595.99.02 |
| Python | 3.12.3 (project `.venv`) |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 build), bf16 autocast, SDPA |
| numpy / pytest | 2.5.4 / 9.2.0 |
| Checkpoints used | `ckpt/base` step 40000, `ckpt/large` step 18000, `ckpt/instruct_v4`, `ckpt/chat_large_v3` |

All commands ran from the project root with `timeout` and with `PYTHONPATH` unset (see **Fixed**).

## Summary

| suite / check | command | passed | failed | skipped | duration | status |
|---|---|---|---|---|---|---|
| pytest | `.venv/bin/python -m pytest -q` | 145 | 0 | 0 | 79 s | ✅ |
| lint | `.venv/bin/python scripts/check_lint.py` | 0 problems | 0 | 0 | 1 s | ✅ |
| report check | `.venv/bin/python scripts/check_report.py` | OK | 0 | 0 | <1 s | ✅ |
| EVAL.md links | `.venv/bin/python scripts/make_eval.py --check` | 23 links | 0 | 0 | <1 s | ✅ |
| env check (GPU) | `.venv/bin/python scripts/check_env.py` | OK | 0 | 0 | 2 s | ✅ |
| tokenizer | `.venv/bin/python scripts/check_tokenizer.py` | OK | 0 | 0 | 3 s | ✅ |
| token files | `.venv/bin/python scripts/check_tokens.py` | OK | 0 | 0 | <1 s | ✅ |
| attention (GPU) | `.venv/bin/python scripts/check_attention.py` | OK | 0 | 0 | 4 s | ✅ |
| RoPE (GPU) | `.venv/bin/python scripts/check_rope.py` | OK | 0 | 0 | 4 s | ✅ |
| model / checkpoint (GPU) | `.venv/bin/python scripts/check_model.py` | OK | 0 | 0 | 12 s | ✅ |
| LR schedule | `.venv/bin/python scripts/check_schedule.py` | OK | 0 | 0 | 13 s | ✅ |
| grad accumulation (GPU) | `.venv/bin/python scripts/check_accum.py` | OK | 0 | 0 | 5 s | ✅ |
| data loaders | `.venv/bin/python scripts/check_loader.py` | OK | 0 | 0 | 1 s | ✅ |
| KV-cache bench (GPU) | `scripts/bench_kv.py --ckpt ckpt/base` | outputs identical | 0 | 0 | 7 s | ✅ |
| inference bench (GPU) | `scripts/infer_bench.py ckpt/base ckpt/large` | ran | 0 | 0 | 167 s | ✅ (timings noisy, see below) |
| val perplexity (GPU) | `scripts/eval_ppl.py ckpt/base ckpt/large --iters 200` | ran | 0 | 0 | 71 s | ✅ |
| int8 quantization (GPU) | `scripts/eval_int8.py ckpt/base ckpt/large` | ran | 0 | 0 | 86 s | ✅ |
| full demo (GPU) | `bash scripts/demo.sh` | DONE | 0 | 0 | 20 s | ✅ |
| full regression | `bash scripts/regress.sh` | 6/6 steps, `RESULT OK` | 0 | 0 | 56 s | ✅ |
| overfit check | `scripts/check_overfit.py` | – | – | – | – | ⏭ trains a model |
| resume check | `scripts/check_resume.py` | – | – | – | – | ⏭ trains a model |
| training throughput | `scripts/bench.py`, `scripts/bench_large.py` | – | – | – | – | ⏭ runs training steps |

⏭ These checks run real training steps, and this pass ran no training. pytest still covers the same code paths on
small models: `test_check_overfit.py`, `test_check_resume.py`, `test_train.py` and `test_checkpoint.py`. To run
them, use `timeout 20m .venv/bin/python scripts/<name>.py` with about 6 GB of free VRAM.

Raw output is in [`test-results/`](test-results/).

## Key metrics

**Validation loss** (200 × 32 fixed windows of 256 tokens, 1,638,400 tokens, seed 1234), from [`test-results/large_vs_base.md`](test-results/large_vs_base.md):

| model | params | step | val loss | perplexity |
|---|---|---|---|---|
| base-29M | 29.4M | 40000 | 1.2410 | 3.459 |
| large-91M | 91.3M | 18000 | 1.2192 | 3.384 |

![validation loss](media/val_loss.png)

**Int8 weight-only quantization** (idle-GPU rerun, [`test-results/infer_bench_int8_rerun.md`](test-results/infer_bench_int8_rerun.md)):

| model | weights | val loss | Δ loss | size | tok/s B=1 | tok/s B=8 |
|---|---|---|---|---|---|---|
| base-29M | fp32 | 1.2410 | – | 112 MB | 451 | 3514 |
| base-29M | int8 | 1.2412 | +0.0001 | 44 MB | 356 | 2755 |
| large-91M | fp32 | 1.2192 | – | 348 MB | 304 | 2416 |
| large-91M | int8 | 1.2193 | +0.0002 | 111 MB | 238 | 1757 |

**KV cache** (base, greedy decoding, 240 new tokens): B=1: 375 → 577 tok/s (1.54×); B=8: 531 → 4613 tok/s (8.70×).
Cached and uncached outputs are token-identical. The full `infer_bench` base-model rows match
[`infer_bench.md`](infer_bench.md) within a few percent (for example, base fp32 B=8 with cache: 4738 tok/s now, 4478 tok/s before).

![KV cache speed](media/kv_speed.png)

**Other checks:** the tokenizer gives 4.143 bytes/token and encodes at 11.0 MiB/s. SDPA attention fwd+bwd (bf16, 32×256)
runs at 69.7k tok/s with a 3.02 GB peak, and the manual attention path at 51.2k tok/s with 3.70 GB. The accumulation
check peaks at 3.48 GB VRAM, under the 6.5 GB budget. The project folder uses 10.84 GB on disk, under the 12 GB limit.

**Timing note (honest caveat):** other jobs (another project's training and test runs) shared this machine during
the run. The first GPU benchmark pass ([`test-results/infer_bench.md`](test-results/infer_bench.md),
[`test-results/infer_bench_int8.md`](test-results/infer_bench_int8.md)) was slowed a lot by this. On the idle-GPU
rerun, the int8 and base-model numbers match the reference tables. The large-model rows of
`infer_bench_rerun.md` are still noisy. One example is large fp32 B=1 with cache at 61 tok/s, against 375 tok/s in
the reference. These timings are not reliable. All correctness columns (loss, greedy identical) match the reference
exactly. To get clean timings, rerun `scripts/infer_bench.py` with nothing else using the GPU or CPU.

## Fixed

1. **pytest failed to start: `ModuleNotFoundError: No module named 'yaml'`.**
   - *Root cause:* the shell profile sources ROS 2 Jazzy, which puts `/opt/ros/jazzy/...` on `PYTHONPATH`. pytest
     auto-loads the `launch_testing` plugin from there, and that plugin needs `yaml`, which the venv does not
     have. The project code itself had no fault.
   - *Fix:* `scripts/regress.sh` now runs `unset PYTHONPATH` before calling the venv Python, so the regression run
     uses only the project venv. When running pytest by hand in such a shell, use
     `env -u PYTHONPATH .venv/bin/python -m pytest -q`.
2. **`check_attention.py` and `check_accum.py` failed with CUDA out of memory** on the first pass.
   - *Root cause:* another project's training process held 4.7 GB of VRAM, which left about 2.9 GB free. The code
     had no fault: each check stays under 3.7 GB peak by itself.
   - *Fix:* none needed in code. I waited until the GPU was free, then both checks passed (the logs above come from
     the rerun).

## Still failing or skipped

- Nothing fails.
- ⏭ `check_overfit.py`, `check_resume.py`, `bench.py`, `bench_large.py`: skipped because they train. Run them
  yourself on an idle GPU if needed.
