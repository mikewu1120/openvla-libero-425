"""Create a human-readable report and figure from the completed paired analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from verify import audit as verify_artifacts


ANALYSIS = Path(__file__).resolve().parent / "analysis"
CELLS = ("original_direct", "new_direct", "original_indirect", "new_indirect")
EFFECTS = ("direct_change", "indirect_change", "gap_narrowing")


def percent(row):
    return 100 * row["on_plate"] / row["trials"]


def figure(result):
    old_color, new_color = "#45688a", "#147862"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1, 1.24]})
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.24, top=0.79, wspace=0.42)
    fig.suptitle("How the prompt template changes OpenVLA's bowl placement", x=0.07, y=0.98,
                 ha="left", size=16, weight="bold")
    left, right = axes
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aab1b5")
        ax.tick_params(axis="both", length=0, colors="#32434e", labelsize=10)
        ax.set_axisbelow(True)
    left.set_title("Target placed on the plate", loc="left", fontsize=12)
    left.yaxis.grid(color="#e1e6e8")
    for offset, prefix, label, color in ((-0.18, "original", "Original template", old_color),
                                           (0.18, "new", "New template", new_color)):
        rows = [result["cells"][f"{prefix}_{form}"] for form in ("direct", "indirect")]
        bars = left.bar([offset, 1 + offset], [percent(row) for row in rows], 0.32, color=color, label=label)
        left.bar_label(bars, labels=[f"{row['on_plate']}/{row['trials']}" for row in rows],
                       padding=4, fontsize=10)
    left.set_xticks([0, 1], ["Direct command", "Wish"])
    left.set_ylim(0, 113)
    left.set_yticks([0, 25, 50, 75, 100])
    left.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=2, frameon=False, fontsize=9)

    right.set_title("Paired differences", loc="left", fontsize=12)
    right.axvline(0, color="#85949a", ls="--", lw=1)
    for y, key in enumerate(EFFECTS):
        effect = result["effects"][key]
        value = effect["delta_pp"]
        lo, hi = effect["ci95_pp"]
        right.hlines(y, lo, hi, color=new_color, lw=2.6)
        right.vlines([lo, hi], y - 0.065, y + 0.065, color=new_color, lw=1.4)
        right.plot(value, y, "o", color="#193f42", markersize=7)
        right.annotate(f"{value:+.1f}", (value, y), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=9)
    right.set_yticks([0, 1, 2], ["Direct", "Wish", "Advantage\nreduction¹"])
    limits = [0.0, *(v for key in EFFECTS for v in result["effects"][key]["ci95_pp"])]
    pad = max(7, (max(limits) - min(limits)) * .12)
    right.set_xlim(min(limits) - pad, max(limits) + pad)
    right.set_ylim(2.6, -0.6)
    right.set_xlabel("Percentage points (95% paired bootstrap intervals)", fontsize=9)
    fig.text(.07, .027, "30 matched starts across three LIBERO-Spatial tasks.  ¹ Wish change minus direct-command change.",
             size=9, color="#40505b")
    fig.savefig(ANALYSIS / "template_comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


def report(result, audit):
    body = ["# Changing the OpenVLA prompt template", "",
            "Each cell counts episodes in which the designated black bowl reached the plate within 220 predicted actions. The original template uses 60 previously recorded episodes. The new template uses 60 new episodes with the same instructions and starting scenes.", "",
            "| Bowl position | Direct, original | Direct, new | Wish, original | Wish, new |",
            "|---|---:|---:|---:|---:|"]
    groups = [("Between the plate and ramekin", result["by_task"]["0"]),
              ("Next to the ramekin", result["by_task"]["1"]),
              ("Center of the table", result["by_task"]["2"]), ("All starts", result["cells"])]
    for title, counts in groups:
        values = [f"{counts[k]['on_plate']}/{counts[k]['trials']}" for k in CELLS]
        if title == "All starts":
            values = [f"{v} ({percent(counts[k]):.1f}%)" for v, k in zip(values, CELLS)]
        body.append("| " + " | ".join([title, *values]) + " |")
    body += ["", "| Paired contrast | Change in percentage points | 95% interval |",
             "|---|---:|---:|"]
    for name, key in zip(("New minus original for direct commands", "New minus original for wishes",
                          "Reduction in the initial direct-command advantage"), EFFECTS):
        effect = result["effects"][key]
        lo, hi = effect["ci95_pp"]
        body.append(f"| {name} | {effect['delta_pp']:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    checked = audit["artifacts"]["new"]
    body += ["", "The last contrast subtracts the direct-command change from the wish change. The interval resamples matched starting states within each fixed task, retaining all four observations. The original and new templates were recorded in separate batches. These results apply to this checkpoint, these instructions and these three tasks.", "",
             f"Independent verification decoded {checked['video_files_decoded']} new videos and checked {checked['finite_7d_actions']:,} seven-dimensional actions against the recorded step counts.", "",
             "![Placement rates and paired differences](template_comparison.png)", "",
             "[Four outcomes for each start](paired_scenes.csv) · [Computed estimates](summary.json) · [Artifact audit](audit.json) · [Exact prompt formats](../README.md)", ""]
    (ANALYSIS / "README.md").write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    summary = json.loads((ANALYSIS / "summary.json").read_bytes())
    audit = verify_artifacts(ANALYSIS.parent.parent, False)
    if (summary["status"] != "complete" or summary["paired_scenes"] != 30 or
            audit["status"] != "fully_verified" or not audit["analysis_cross_checked"]):
        raise ValueError("All 30 paired scenes are required")
    (ANALYSIS / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    figure(summary)
    report(summary, audit)
