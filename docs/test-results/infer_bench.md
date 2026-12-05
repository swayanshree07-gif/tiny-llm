# Inference speed benchmark

Device cuda (NVIDIA GeForce RTX 5050 Laptop GPU); greedy; prompt 8 random tokens + up to 240 new; median of 3 runs. bf16 = autocast (weights stay fp32). Regenerate with `scripts/infer_bench.py`.

| model | precision | batch | new tokens | no cache tok/s | cache tok/s | speedup | greedy identical |
|---|---|---|---|---|---|---|---|
| base-29M (step 40000) | fp32 | 1 | 240 | 174 | 492 | 2.84x | True (1.0000) |
| base-29M (step 40000) | fp32 | 8 | 240 | 264 | 2654 | 10.05x | True (1.0000) |
| base-29M (step 40000) | bf16 | 1 | 240 | 381 | 404 | 1.06x | False (0.8024) |
| base-29M (step 40000) | bf16 | 8 | 240 | 754 | 2770 | 3.67x | False (0.7182) |
| large-91M (step 18000) | fp32 | 1 | 240 | 58 | 270 | 4.65x | True (1.0000) |
| large-91M (step 18000) | fp32 | 8 | 240 | 88 | 242 | 2.74x | True (1.0000) |
| large-91M (step 18000) | bf16 | 1 | 240 | 27 | 154 | 5.63x | True (1.0000) |
| large-91M (step 18000) | bf16 | 8 | 240 | 281 | 1351 | 4.81x | True (1.0000) |
