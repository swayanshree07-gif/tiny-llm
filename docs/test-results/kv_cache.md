# KV cache benchmark

Model: checkpoint step 40000, device cuda, fp32, greedy, prompt 8 tokens + 240 new (stays within block_size).

| batch | new tokens | no cache tok/s | cache tok/s | speedup | identical |
|---|---|---|---|---|---|
| 1 | 240 | 180 | 288 | 1.60x | True (1.0000) |
| 8 | 240 | 266 | 2694 | 10.11x | True (1.0000) |
