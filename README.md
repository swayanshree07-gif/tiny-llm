# tiny-llm — a small GPT language model from scratch

[![tests](https://github.com/swayanshree07-gif/tiny-llm/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/swayanshree07-gif/tiny-llm/actions/workflows/tests.yml)

tiny-llm is a GPT-style language model written from scratch in PyTorch, without the `transformers` library.
It includes its own byte-level BPE tokenizer, a decoder-only transformer, and a full training loop with
mixed precision, gradient accumulation, cosine LR and checkpoint/resume. It also has validation perplexity
and sampling with temperature, top-k and top-p. The model is trained on a subset of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0) and writes short,
coherent stories. Fine-tunes add instruction following and an interactive chat mode, and a KV cache and
int8 quantization speed up inference.

<p align="center"><img src="docs/media/hero_story.gif" width="640" alt="large model writing a story"></p>
<p align="center"><sub>Real output of <code>scripts/generate.py --ckpt ckpt/large --seed 7</code> (91M model, T=0.8, top-p 0.95), replayed character by character.</sub></p>

Every part is small enough to read. You can follow a story from raw text, through tokens, training,
checkpoints and sampling, without any of it hidden inside a library. A `check_*` script and pytest tests
check each part.

### How it fits together
```mermaid
flowchart LR
  A[TinyStories subset<br/>data/raw] --> B[own byte-level BPE<br/>8192 tokens]
  B --> C[uint16 token .bin<br/>memmap loader]
  C --> D[GPT pretrain<br/>base 29M / large 91M]
  D --> E[instruct fine-tune<br/>v1–v4]
  D --> F[chat fine-tune<br/>chat v1–v3]
  D --> G[generate.py<br/>stories]
  F --> H[chat.py<br/>KV cache]
  D --> I[eval: val ppl, int8,<br/>KV-cache bench → docs/EVAL.md]
```

- **Tokenizer:** own 8192-token byte-level BPE, 4.14 bytes/token. Tokens are stored as uint16, and id 8191 is `<|endoftext|>` (story separator). 176.7M train tokens and 5.4M val tokens.
- **Data loader** (`tinyllm/data.py`): draws random contiguous 257-token windows from a uint16 memmap (x = first 256, y = last 256). It moves about 50–70M tok/s to the GPU, around 600× what training uses.
- **Model:** pre-LayerNorm GPT with RoPE (or learned) positions, PyTorch SDPA attention, tied embeddings and a 256-token context. *base* has 29.4M params (8 layers × 512) and *large* has 91.3M params (12 × 768).

### Model (one block, repeated 8× base / 12× large)
```mermaid
flowchart TB
  T[token ids] --> E[token embedding<br/>tied with output head]
  E --> L1[LayerNorm] --> AT[causal self-attention<br/>RoPE on q,k · SDPA · KV cache]
  AT --> R1((+))
  E --> R1
  R1 --> L2[LayerNorm] --> M[MLP 4× GELU] --> R2((+))
  R1 --> R2
  R2 --> LF[final LayerNorm] --> H[logits over 8192 tokens]
```

### Training loop (`tinyllm/train.py`)
```mermaid
flowchart TD
  S[load config + resume latest ckpt] --> B[sample random 257-token windows]
  B --> F[bf16 autocast forward, loss / k]
  F --> G{k micro-batches done?}
  G -- no --> B
  G -- yes --> C[clip grads → AdamW step<br/>warmup + cosine LR]
  C --> V{eval step?}
  V -- yes --> E[val loss / ppl → metrics.jsonl<br/>save ckpt, keep latest 2]
  V -- no --> T
  E --> T{max steps, time budget<br/>or SIGTERM?}
  T -- no --> B
  T -- yes --> X[final eval + checkpoint]
```
The loop uses bf16 autocast, gradient accumulation, gradient clipping, AdamW with decay groups, and
warmup + cosine LR. It also supports JSON configs with CLI overrides, optional `torch.compile` (+31% throughput),
optional gradient checkpointing (`model.grad_checkpoint`), and weights-only `init_from` for fine-tunes.
Resuming is bit-exact (tested): a 10 + resume + 10 step run matches a straight 20-step run.

### Results
- **Base model** (`ckpt/base`): 40,000 steps (655M tokens), val loss **1.229** (perplexity 3.42). Its stories are coherent and end on their own (`samples/suite_step40000.md`).
- **Large model** (`ckpt/large`): 18,000 steps (295M tokens), val loss **1.208** (perplexity 3.35). On the same 1.6M held-out tokens it scores 1.219, against 1.241 for base, after 2.2× fewer training tokens (`docs/large_vs_base.md`).

![validation loss](docs/media/val_loss.png)

*Validation loss vs training tokens from `ckpt/{base,large}/metrics.jsonl`: the 91M model reaches lower loss with fewer tokens.*

- **Ablations** at 49M tokens: RoPE 1.557 vs learned positions 1.587. LR 1.2e-3 (1.519) beats 6e-4 (1.557) and 3e-4 (1.645). A 32k-token batch at equal tokens is worse (1.624).
- **Instruction fine-tune:** prompts such as `Write a short story that uses the words "a", "b" and "c"` or `... that begins with: "<sentence>"`. The best version (v4) weights the loss on requested-word tokens ×5. It follows **25.0% / 39.0%** of prompts (fixed / salient-word prompts), and "begins with" prompts reach 87–89%.
- **Chat fine-tune** of the large model, with the template `User: <msg>\nAssistant: <reply><|endoftext|>` and loss on replies only. The best version (chat v3) follows 20.5% of prompts.

![follow rate](docs/media/follow_rate.png)

*Share of 200 held-out prompts each fine-tune follows (table in `docs/EVAL.md`). Weighting requested-word tokens ×5 (instruct v4) helped most.*

![chat demo](docs/media/chat_demo.gif)

*Real `scripts/chat.py --ckpt ckpt/chat_large_v3 --seed 3` session (piped input, replayed). Note that the story ignores "ball": prompt following is only about 20%.*

- **KV cache:** greedy output is identical with and without the cache. The cache is 1.6–3× faster at batch 1 and up to 25× faster at batch 32 (base bf16 at B=32 ≈ 13k tok/s, large ≈ 6.9k tok/s).
- **Int8 weight-only quantization** (`tinyllm/quant.py`): val loss goes up by only +0.0001 (base) / +0.0002 (large), and weights are 2.5–3.1× smaller. It is about 25% slower because weights are dequantized on the fly.

![KV cache speed](docs/media/kv_speed.png)

*Measured tokens/s with and without the KV cache (`docs/infer_bench.md`); the cache wins 8–25× at batch 8–32.*

- **Known limit:** the context is 256 tokens. A full story reply (~150 tokens) pushes older chat turns out of the context. See `--min-new` under [How to run](#how-to-run).

The full write-up is in [`docs/REPORT.md`](docs/REPORT.md) (architecture, loss curves, large vs base,
fine-tunes, inference, and what changed the results). The numbers are collected in [`docs/EVAL.md`](docs/EVAL.md).

### Repository layout
```mermaid
flowchart LR
  R[tiny-llm] --> P[tinyllm/<br/>model, BPE, data, train,<br/>generate, chat, quant]
  R --> SC[scripts/<br/>train / generate / chat / eval /<br/>bench / check_* CLIs]
  R --> CF[configs/<br/>base, large, instruct, chat, sweeps]
  R --> TS[tests/ pytest]
  R --> DC[docs/<br/>REPORT, EVAL, benches,<br/>figures/, media/]
  R --> SM[samples/ generated stories]
  R --> TL[tools/make_media.py<br/>README visuals]
  R -.git-ignored.-> DK[data/ ckpt/ .venv/]
```
```
tinyllm/   tokenizer (bpe.py, bpe_ref.py, tokenizer.py), data.py, model.py, optim.py,
           checkpoint.py, train.py, generate.py, chat.py, quant.py, instruct.py, quality.py
scripts/   command-line tools: data, tokenizer, train, generate, chat, eval, bench, check_*,
           demo.sh, regress.sh
configs/   base.json, large.json, smoke.json (small quick model), instruct*.json, chat_large*.json,
           abl_pos_*.json, sweep_*.json
tests/     pytest suite
docs/      REPORT.md, EVAL.md, benchmark and eval tables, figures/, media/
samples/   generated stories and a chat session
```

## System requirements

- **OS:** Linux (tested on Ubuntu with kernel 7.0). Other systems with Python and PyTorch should work for CPU use, but they are untested.
- **Python:** 3.10 or newer (tested with 3.12.3), with `venv`. On Ubuntu/Debian: `sudo apt install python3 python3-venv python3-pip`.
- **GPU (recommended):** an NVIDIA GPU with CUDA. Development used an RTX 5050 Laptop GPU (Blackwell, sm_120, 8 GB VRAM), which needs a **CUDA 12.8+ build of PyTorch** (`cu128` wheel). Only the NVIDIA driver is needed, not the CUDA toolkit/nvcc. The configs stay under about 6.5 GB of VRAM (the large model peaks at 4.95 GB).
- **Without a GPU:** generation, chat, the demo (`--device cpu`) and the tests run on the CPU, only more slowly. Training on the CPU is not practical.
- **CPU/RAM:** any modern x86-64 CPU. 16 GB of RAM is a comfortable amount (the data is read through memory maps).
- **Disk:** about 12 GB for everything: the PyTorch venv is about 6.8 GB, the data about 1.4 GB, and checkpoints about 0.35 GB (base) to 1.1 GB (large) each. Only the latest 2 are kept per run.
- **Python packages:** `torch` (installed separately from the CUDA 12.8 index), plus `numpy`, `regex`, `tqdm`, `matplotlib` and `pytest` from `requirements.txt`.
- **Network:** needed once to download TinyStories from Hugging Face.
- **Trained checkpoints are not in git.** You train them yourself (see below). Commands that load a checkpoint fail until it exists, and tests that need data or checkpoints are skipped.

## How to run

1. **Clone the repository**
   ```bash
   git clone https://github.com/swayanshree07-gif/tiny-llm.git
   cd tiny-llm
   ```

2. **Create the venv and install the dependencies**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python scripts/check_env.py      # GPU / bf16 / SDPA sanity check
   ```
   If you have no NVIDIA GPU, run `.venv/bin/pip install torch` instead of the first pip line.
   If `check_env.py` reports no CUDA or "no kernel image" on a new GPU, reinstall torch from the `cu128` index above and update the NVIDIA driver.

3. **Run the tests** (fast, and they need no data)
   ```bash
   .venv/bin/python -m pytest -q
   .venv/bin/python scripts/check_lint.py     # stdlib lint: unused imports, docstrings, type hints
   ```
   You should see all tests pass, with some skipped until the data and checkpoints exist.
   Latest run: all 145 tests pass and `regress.sh` reports `RESULT OK`. See the [full test results](docs/TEST_RESULTS.md).

4. **Download the data and build the tokenizer**
   ```bash
   .venv/bin/python scripts/download_data.py --train-mb 700            # -> data/raw/{train,valid}.txt
   .venv/bin/python scripts/train_tokenizer.py --mb 200 --vocab 8192   # -> data/tok/tokenizer.json (~25 s)
   .venv/bin/python scripts/tokenize_data.py                           # -> data/tok/{train,valid}.bin + meta.json (~1 min)
   ```
   This downloads the full validation file and the first 700 MiB of the TinyStories V2 train file, cut at a story boundary.
   If the download is interrupted, run the same command again. Use a smaller `--train-mb` if disk space is tight.

5. **Train the base model**
   ```bash
   mkdir -p .logs
   timeout 45m .venv/bin/python scripts/train.py --config configs/base.json > .logs/base.log 2>&1
   ```
   Each run is capped at 45 minutes. **Run the same command again to continue**: the run resumes from its latest
   checkpoint until it reaches `max_steps` (40,000 for base). When `timeout` stops the run, the current step finishes,
   then a validation eval runs and a checkpoint is saved. Watch progress with `tail -f .logs/base.log`. Send output to a
   log file as shown, not to `| tail`.
   The run directory `ckpt/base/` holds `config.json`, `metrics.jsonl` (train loss, LR, grad norm, tok/s,
   peak memory, val loss/perplexity) and the latest 2 `ckpt_<step>.pt` files (~350 MB each).
   If you run out of VRAM, lower the batch size and raise the accumulation steps so that tokens per step stay the same, for example
   `--set train.batch_size=16 train.grad_accum=4` (the default is 32 × 2).

6. **Generate stories**
   ```bash
   .venv/bin/python scripts/generate.py --ckpt ckpt/base --prompt "Once upon a time" -n 3 --temperature 0.8 --top-p 0.95
   ```
   You should see three short children's stories. Use `--top-k K` for top-k sampling, `--temperature 0` for greedy decoding,
   `--seed N` for repeatable output, `--device cpu` to run without a GPU, and `--no-cache` to turn off the KV cache.

7. **Run the demo and the full regression check** (these need the checkpoints from the next section)
   ```bash
   bash scripts/demo.sh            # base + large stories, instruct story, scripted chat (~12 s on GPU)
   bash scripts/demo.sh --quick    # base stories + chat only, 60 new tokens
   bash scripts/demo.sh --device cpu
   bash scripts/regress.sh         # pytest, lint, report/EVAL checks, quick demo, disk < 12 GB -> "RESULT OK"
   ```
   If the demo prints `missing checkpoint in ckpt/...`, train that model first. Without CUDA, it switches to the CPU on its own.

### Larger model, fine-tunes and chat
```bash
# large model: 91.3M params, 4.95 GB peak VRAM, 18,000 steps (rerun ~4 times to finish)
timeout 45m .venv/bin/python scripts/train.py --config configs/large.json > .logs/large.log 2>&1

# instruction fine-tune v4 (best), starts from ckpt/base
.venv/bin/python scripts/build_instruct.py --out data/instruct_v3 --train 160000 --word-mode salient
.venv/bin/python scripts/mark_words.py --data data/instruct_v3            # -> train_wordmask.npz
timeout 25m .venv/bin/python scripts/train.py --config configs/instruct_v4.json > .logs/instruct_v4.log 2>&1
.venv/bin/python scripts/eval_instruct.py --ckpt ckpt/instruct_v4 --prompts data/instruct_v3/valid_prompts.jsonl --out docs/instruct_eval_v4_on_v3.md

# chat fine-tune v3 (best), starts from ckpt/large
.venv/bin/python scripts/build_chat.py --mode three --out data/chat_v3
timeout 40m .venv/bin/python scripts/train.py --config configs/chat_large_v3.json > .logs/chat_large_v3.log 2>&1
```
The instruction and chat examples are built from the downloaded stories, so nothing extra is downloaded.
Other configs (`instruct.json`, `instruct_v2.json`, `instruct_v3.json`, `chat_large.json`, `chat_large_v2.json`) are the
earlier, weaker versions. Every script lists its options with `--help`.

**Interactive chat** (KV cache, `/reset` clears the history, `/quit` exits):
```bash
.venv/bin/python scripts/chat.py --ckpt ckpt/chat_large_v3 --temperature 0.8 --top-p 0.95
printf 'Hello!\nTell me a story.\n' | .venv/bin/python scripts/chat.py --ckpt ckpt/chat_large_v3 --max-turns 2
```
History is cut to fit the 256-token context. `--min-new N` (default 120) keeps old turns only while at least N reply
tokens still fit. A small value such as `--min-new 40` keeps more history but gives shorter replies.
An example session is in `samples/chat_session.md`.

### Evaluation, benchmarks and plots
```bash
.venv/bin/python scripts/plot_metrics.py ckpt/base/metrics.jsonl --out docs/figures/loss.png
.venv/bin/python scripts/sample_suite.py --ckpt ckpt/base --out samples/suite.md        # prompts x settings + stats
.venv/bin/python scripts/compare_runs.py ckpt/runA ckpt/runB --labels A B --out docs/figures/cmp.png   # add --x tokens for different batch sizes
.venv/bin/python scripts/bench.py --out docs/bench.md                                   # throughput / VRAM table
.venv/bin/python scripts/bench_kv.py --ckpt ckpt/base --out docs/kv_cache.md            # KV cache speedup
timeout 1200 .venv/bin/python scripts/make_eval.py      # rebuilds docs/EVAL.md (perplexity, follow rates, ablations)
.venv/bin/python scripts/check_report.py                # docs/REPORT.md sections, links and numbers match EVAL.md
bash scripts/run_abl_pos.sh   # RoPE vs learned positions (2 x ~10 min GPU) -> docs/figures/abl_pos.png
bash scripts/run_sweep.sh     # LR / batch sweep (3 x ~10 min GPU) -> docs/figures/sweep.png; run run_abl_pos.sh first
```
Other tools: `scripts/eval_ppl.py`, `scripts/eval_int8.py`, `scripts/infer_bench.py`, `scripts/prompt_sensitivity.py`
and `scripts/bench_large.py`. Run any of them with `--help`.

### Quick experiments
Any config key can be overridden from the command line. `configs/smoke.json` is a small model for fast tests:
```bash
.venv/bin/python scripts/train.py --config configs/smoke.json --set train.max_steps=200 model.pos=learned
```

<details>
<summary>Correctness checks (one script per component)</summary>

```bash
.venv/bin/python scripts/check_tokenizer.py            # full-val round-trip, .bin matches, bytes/token
.venv/bin/python scripts/check_tokenizer.py --split train --mb 50   # same on a train prefix
.venv/bin/python scripts/check_tokens.py               # .bin sizes vs meta, id range, random slices readable
.venv/bin/python scripts/check_loader.py               # batches: y == x shifted, ids in range, resume, GPU speed
.venv/bin/python scripts/check_model.py                # param count, init, causality, grads, checkpoint load
.venv/bin/python scripts/check_attention.py            # trained model: manual == SDPA attention, causality, cached chunk
.venv/bin/python scripts/check_rope.py                 # RoPE relative-position property, shift invariance
.venv/bin/python scripts/check_overfit.py              # overfit one batch to < 0.1 at full size (~15 s)
.venv/bin/python scripts/check_accum.py                # grad accum k×(B/k) == 1×B, clipping, decay groups (~10 s)
.venv/bin/python scripts/check_schedule.py             # warmup+cosine values; logs the LR curve to docs/figures/lr_*.png
.venv/bin/python scripts/check_resume.py               # 20 steps == 10 + save + resume + 10, bit-exact (~20 s)
```
Most of these need the tokenized data, and some need a trained `ckpt/base`.
</details>
