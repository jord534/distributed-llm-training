# Single GPU shakeout (3b, s1337)

run: `3b_single_s1337` on one RTX 6000, config [`configs/train/3b_single.yaml`](../configs/train/3b_single.yaml)

Ministral 3B (fp32 weights, bf16 autocast), micro batch 2, accumulation 4 (8 conversations per step), lr 1e-5 with 5 warmup steps, 50 steps, eval every 25

the point was to check that the full pipeline runs end to end on the 3B model, not to train it

## Loss

![loss](plots/3b_single_s1337/loss.png)

train loss starts around 1.5, which makes sense for a pretrained model. val loss goes from ~1.27 at step 25 to ~1.24 at step 50

50 steps is too few to say anything about training itself

## Takeaways

- the run looked healthy: train loss is noisy at 8 conversations per step, but val loss goes down
- the pipeline works on the 3B model, ready for the multi-gpu runs
