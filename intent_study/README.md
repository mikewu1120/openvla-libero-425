# Direct commands and indirect requests in OpenVLA

We evaluate one frozen policy, the official OpenVLA-7B checkpoint adapted to LIBERO-Spatial, loaded in NF4. The experiment asks whether an explicit desired end state expressed as a wish leads to the same behavior as the benchmark command. It also measures how often the policy chooses that end state when asked to tidy up.

[Results across all 30 scenes](analysis/README.md) · [Per-episode measurements](analysis/episodes.csv) · [Artifact verification](analysis/audit.json)

## Design

The [protocol](protocol.json) specifies the exact strings, three tasks, ten initial states per task, and a 220-action limit. The target is the black bowl between the plate and the ramekin, next to the ramekin, or in the center of the table. Every task–state pair receives all four prompts in a freshly reset scene, with the same model and seeds. This gives 30 matched blocks and 120 planned simulations.

| Condition | Prompt form | Meaning of the endpoint |
|---|---|---|
| `direct` | Original benchmark command to pick up the bowl and place it on the plate | Fulfillment of the requested placement |
| `indirect` | “I'd like [the specified bowl] to end up on the plate.” | Fulfillment of the requested placement |
| `tidy` | “I'm cleaning the table. Could you tidy up the plate and [the specified bowl]?” | Frequency of the bowl-on-plate behavior among several plausible tidying responses |
| `context_direct` | “I'm cleaning the table.” followed by the exact benchmark command | Fulfillment of the requested placement with the cleaning context |

A positive outcome means that the simulator's designated bowl-on-plate goal was reached within 220 predicted actions after ten settling steps. The primary contrast is `indirect` minus `direct`. The two secondary contrasts compare adding the cleaning context to a direct command, then changing that contextualized command to the open tidying request. The latter changes both the wording and the specificity of the destination. Multiple responses to “tidy up” are reasonable. The bowl-on-plate count cannot score general tidying ability, or establish that the policy inferred a user's intent.

## Run from the repository root

For the Windows setup used on the RTX 5070 Ti and instructions for a fresh independent run, see [Windows and RTX 5070 Ti](WINDOWS.md).

Use the project Python environment with CUDA and a complete local copy of the pinned checkpoint in `models/openvla-7b-finetuned-libero-spatial`. The evaluation imports the repository's OpenVLA and LIBERO submodules and `run_libero_4080.py`.

```powershell
python intent_study/run.py --dry-run
python intent_study/run.py --limit 1
python intent_study/run.py
python intent_study/summarize.py --results intent_study/results --out intent_study/analysis
python intent_study/verify.py .
```

The evaluator records one `result.json` and `video.mp4` per completed case under `intent_study/results/`. The full command resumes compatible completed cases, including the one-case pilot. Operational errors are recorded separately and can be retried. Raw video exports may be large.

Each case also includes `executed_actions.npy`. The saved `prompt` preserves the complete question sent to the policy. The checkpoint interface embeds the instruction after “What action should the robot take to …?”. Full-sentence wishes and cleaning requests can sound awkward in that slot. The measured differences therefore include how well those sentences fit the prompt template. LIBERO ends a rollout on the first time the specified bowl satisfies the on-plate predicate. The open tidying request allows other sensible outcomes.

The summarizer runs on CPU with the Python standard library. `episodes.csv` contains individual completed cases. `summary.json` records expected and completed counts, the number of fully paired blocks, per-task and aggregate event counts, and matched percentage-point differences. During an incomplete run the raw rates use the available denominator for each condition, and contrasts use only blocks with all four observations. For a complete run, 95% percentile intervals resample the ten starting states inside each fixed task 5,000 times, retaining the pairings. These intervals describe state variability for the three tasks and one frozen checkpoint.
