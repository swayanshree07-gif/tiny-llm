"""Render README media from real project outputs (no model code changes).

Inputs: docs/media/story_large.txt (scripts/generate.py output), docs/media/chat_session.txt
(scripts/chat.py output), ckpt/*/metrics.jsonl, docs/EVAL.md, docs/infer_bench.md.
  .venv/bin/python tools/make_media.py
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/media"
BG, FG, DIM, ACC, ACC2 = (22, 24, 30), (225, 228, 235), (130, 136, 150), (110, 200, 140), (120, 170, 255)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def terminal_gif(segments: list[tuple[str, tuple, bool]], path: Path, title: str, width=640, height=420,
                 cols=68, chunk=6) -> None:
    """segments: (text, color, animate). Text revealed `chunk` chars per frame when animate."""
    f, ft = font(13), font(12)
    lh = 17
    frames, durs = [], []
    shown: list[tuple[str, tuple]] = []

    def render() -> Image.Image:
        im = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, width, 24], fill=(40, 43, 52))
        for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
            d.ellipse([10 + i * 18, 7, 20 + i * 18, 17], fill=c)
        d.text((70, 5), title, font=ft, fill=DIM)
        lines: list[tuple[str, tuple]] = []
        for text, col in shown:
            for para in text.split("\n"):
                for ln in textwrap.wrap(para, cols) or [""]:
                    lines.append((ln, col))
        maxl = (height - 36) // lh
        for i, (ln, col) in enumerate(lines[-maxl:]):
            d.text((12, 32 + i * lh), ln, font=f, fill=col)
        return im

    for text, col, anim in segments:
        if not anim:
            shown.append((text, col))
            frames.append(render()); durs.append(500)
            continue
        shown.append(("", col))
        for i in range(chunk, len(text) + chunk, chunk):
            shown[-1] = (text[:i], col)
            frames.append(render()); durs.append(60)
    durs[-1] = 3000
    pal = [fr.convert("P", palette=Image.ADAPTIVE, colors=16) for fr in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    print(path, len(frames), "frames", f"{sum(durs)/1000:.1f}s", path.stat().st_size // 1024, "KB")


def story_gif() -> None:
    raw = (OUT / "story_large.txt").read_text().splitlines()
    body = "\n".join(l for l in raw if not l.startswith(("#", "---"))).strip()
    prompt = "Once upon a time"
    terminal_gif([("$ python scripts/generate.py --ckpt ckpt/large --seed 7", DIM, False),
                  (f'prompt: "{prompt}"', ACC2, False), (body, FG, True)],
                 OUT / "hero_story.gif", "tiny-llm · large-91M · T=0.8 top-p=0.95", chunk=7)


def chat_gif() -> None:
    segs = [("$ python scripts/chat.py --ckpt ckpt/chat_large_v3", DIM, False)]
    for blk in (OUT / "chat_session.txt").read_text().strip().split("\n\n"):
        if blk.startswith("User:"):
            segs.append((blk, ACC2, True))
        else:
            segs.append((blk, FG, True))
    terminal_gif(segs, OUT / "chat_demo.gif", "tiny-llm · chat-v3 (91M)", height=460, chunk=9)


def jl(p):
    return [json.loads(l) for l in open(p)]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def curves() -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=100)
    for run, lab, c, tps in [("base", "base 29M (8×512)", "#4a7fd4", 16384), ("large", "large 91M (12×768)", "#d4664a", 16384)]:
        v = [r for r in jl(ROOT / f"ckpt/{run}/metrics.jsonl") if r["type"] == "val" and r["step"] > 0]
        ax.plot([r["step"] * tps / 1e6 for r in v], [r["loss"] for r in v], label=lab, color=c, lw=2)
    ax.set_xlabel("training tokens (M)"); ax.set_ylabel("validation loss"); ax.set_ylim(1.1, 2.2)
    ax.set_title("Validation loss (from ckpt/*/metrics.jsonl)"); ax.legend(frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "val_loss.png"); plt.close(fig)


def follow() -> None:
    rows = re.findall(r"^\| ([^|]+) \| ([\d.]+)% \| \[", (ROOT / "docs/EVAL.md").read_text(), re.M)
    names, vals = [r[0].strip() for r in rows], [float(r[1]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=100)
    cols = ["#d4664a" if "large" in n or "chat" in n else "#4a7fd4" for n in names]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("prompts followed (%, 200 held-out prompts)")
    ax.set_title("Prompt following after fine-tuning (docs/EVAL.md)"); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "follow_rate.png"); plt.close(fig)


def speed() -> None:
    rows = re.findall(r"^\| (\S+)-\d+M \(step \d+\) \| fp32 \| (\d+) \| \d+ \| (\d+) \| (\d+) \|",
                      (ROOT / "docs/infer_bench.md").read_text(), re.M)
    rows = [r for r in rows if r[0] in ("base", "large")]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=100)
    labels = [f"{m}\nB={b}" for m, b, *_ in rows]
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [int(r[2]) for r in rows], 0.4, label="no cache", color="#9aa3b5")
    ax.bar([i + 0.2 for i in x], [int(r[3]) for r in rows], 0.4, label="KV cache", color="#3fa06a")
    ax.set_xticks(list(x), labels); ax.set_yscale("log"); ax.set_ylabel("tokens / s (log)")
    ax.set_title("Greedy decoding speed, fp32, RTX 5050 (docs/infer_bench.md)"); ax.legend(frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "kv_speed.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    story_gif(); chat_gif(); curves(); follow(); speed()
