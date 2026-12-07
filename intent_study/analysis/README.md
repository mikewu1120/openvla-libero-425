# Which instructions lead OpenVLA to put the bowl on the plate?

The same frozen LIBERO-Spatial checkpoint ran all four prompts on the same 30 starting scenes on an RTX 5070 Ti. Each cell counts episodes in which the simulator registered the designated bowl on the plate within 220 actions. For the open tidying request, this is one possible response to the request.

| Instruction | Bowl between plate and ramekin | Bowl next to ramekin | Bowl at table center | All scenes |
|---|---:|---:|---:|---:|
| Direct command | 10/10 | 9/10 | 6/10 | 25/30 (83.3%) |
| Desired end state | 7/10 | 1/10 | 5/10 | 13/30 (43.3%) |
| Open tidying request | 3/10 | 0/10 | 5/10 | 8/30 (26.7%) |
| Cleaning context + direct command | 9/10 | 6/10 | 7/10 | 22/30 (73.3%) |

## Paired differences

| Comparison | Difference (percentage points) | 95% paired bootstrap interval | First condition only | Second condition only |
|---|---:|---:|---:|---:|
| Desired end state minus Direct command | -40.0 | [-53.3, -26.7] | 0 | 12 |
| Cleaning context + direct command minus Direct command | -10.0 | [-23.3, +3.3] | 1 | 4 |
| Open tidying request minus Cleaning context + direct command | -46.7 | [-63.3, -30.0] | 0 | 14 |

Each comparison pairs outcomes from identical initial images and simulator states. The intervals resample initial states within each of the three fixed tasks. All three tasks involve a black bowl and plate. Each condition uses a single wording per task. The checkpoint wraps each instruction in the same question, which can sound awkward with full-sentence requests.

The independent [artifact audit](audit.json) decoded 120 videos and verified 18,420 seven-dimensional actions. [Episode table](episodes.csv) · [Machine-readable summary](summary.json) · [Experiment protocol](../README.md)

## Watch all four runs from the same initial state

Task 0, starting state 0 (the first scheduled scene). [Direct command](../results/task0_state00_direct/video.mp4) · [Desired end state](../results/task0_state00_indirect/video.mp4) · [Open tidying request](../results/task0_state00_tidy/video.mp4) · [Cleaning context + direct command](../results/task0_state00_context_direct/video.mp4)
