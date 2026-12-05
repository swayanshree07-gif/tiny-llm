# Int8 weight-only quantization

Per-output-channel symmetric int8 for every Linear (incl. LM head; embeddings/LayerNorm stay fp32), `tinyllm/quant.py`. Val loss on 200×32 fixed windows (seed 1234), bf16 autocast. Size = persistent weights in memory. tok/s = cached greedy, bf16 autocast, 240 new tokens. Regenerate with `scripts/eval_int8.py`.

| model | step | weights | val loss | ppl | Δ loss | size MB | tok/s B=1 | tok/s B=8 |
|---|---|---|---|---|---|---|---|---|
| base-29M | 40000 | fp32 | 1.2410 | 3.459 | – | 112 | 451 | 3514 |
| base-29M | 40000 | int8 | 1.2412 | 3.460 | +0.0001 | 44 | 356 | 2755 |
| large-91M | 18000 | fp32 | 1.2192 | 3.384 | – | 348 | 304 | 2416 |
| large-91M | 18000 | int8 | 1.2193 | 3.385 | +0.0002 | 111 | 238 | 1757 |
