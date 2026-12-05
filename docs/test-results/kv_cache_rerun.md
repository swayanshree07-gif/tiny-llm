# KV cache benchmark

Model: checkpoint step 40000, device cuda, fp32, greedy, prompt 8 tokens + 240 new (stays within block_size).

| batch | new tokens | no cache tok/s | cache tok/s | speedup | identical |
|---|---|---|---|---|---|
| 1 | 240 | 375 | 577 | 1.54x | True (1.0000) |
| 8 | 240 | 531 | 4613 | 8.70x | True (1.0000) |
