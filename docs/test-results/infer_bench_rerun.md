# Inference speed benchmark

Device cuda (NVIDIA GeForce RTX 5050 Laptop GPU); greedy; prompt 8 random tokens + up to 240 new; median of 3 runs. bf16 = autocast (weights stay fp32). Regenerate with `scripts/infer_bench.py`.

| model | precision | batch | new tokens | no cache tok/s | cache tok/s | speedup | greedy identical |
|---|---|---|---|---|---|---|---|
| base-29M (step 40000) | fp32 | 1 | 240 | 350 | 596 | 1.70x | True (1.0000) |
| base-29M (step 40000) | fp32 | 8 | 240 | 526 | 4738 | 9.01x | True (1.0000) |
| base-29M (step 40000) | bf16 | 1 | 240 | 498 | 460 | 0.92x | False (0.8024) |
| base-29M (step 40000) | bf16 | 8 | 240 | 1614 | 3606 | 2.23x | False (0.7182) |
| large-91M (step 18000) | fp32 | 1 | 240 | 121 | 61 | 0.50x | True (1.0000) |
| large-91M (step 18000) | fp32 | 8 | 240 | 165 | 268 | 1.62x | True (1.0000) |
| large-91M (step 18000) | bf16 | 1 | 240 | 28 | 26 | 0.92x | True (1.0000) |
| large-91M (step 18000) | bf16 | 8 | 240 | 589 | 1190 | 2.02x | True (1.0000) |
