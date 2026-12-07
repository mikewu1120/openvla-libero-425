# Changing the OpenVLA prompt template

Each cell counts episodes in which the designated black bowl reached the plate within 220 predicted actions. The original template uses 60 previously recorded episodes. The new template uses 60 new episodes with the same instructions and starting scenes.

| Bowl position | Direct, original | Direct, new | Wish, original | Wish, new |
|---|---:|---:|---:|---:|
| Between the plate and ramekin | 10/10 | 9/10 | 7/10 | 7/10 |
| Next to the ramekin | 9/10 | 2/10 | 1/10 | 0/10 |
| Center of the table | 6/10 | 8/10 | 5/10 | 4/10 |
| All starts | 25/30 (83.3%) | 19/30 (63.3%) | 13/30 (43.3%) | 11/30 (36.7%) |

| Paired contrast | Change in percentage points | 95% interval |
|---|---:|---:|
| New minus original for direct commands | -20.0 | [-36.7, -3.3] |
| New minus original for wishes | -6.7 | [-20.0, +6.7] |
| Reduction in the initial direct-command advantage | +13.3 | [-3.3, +30.0] |

The last contrast subtracts the direct-command change from the wish change. The interval resamples matched starting states within each fixed task, retaining all four observations. The original and new templates were recorded in separate batches. These results apply to this checkpoint, these instructions and these three tasks.

Independent verification decoded 60 new videos and checked 9,769 seven-dimensional actions against the recorded step counts.

![Placement rates and paired differences](template_comparison.png)

[Four outcomes for each start](paired_scenes.csv) · [Computed estimates](summary.json) · [Artifact audit](audit.json) · [Exact prompt formats](../README.md)
