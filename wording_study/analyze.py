"""Analyze the 10-task wording study exactly as planned in protocol.json (CPU, numpy/scipy/matplotlib).

    python wording_study/analyze.py            # writes wording_study/analysis/{summary.json,episodes.csv,*.pdf}

Only starts with all eight wordings present enter the paired statistics, so the script also works mid-run.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "analysis"
PROTO = json.loads((HERE / "protocol.json").read_bytes())
CONDS = list(PROTO["conditions"])
EXISTING = PROTO["reused_rollouts"]["conditions"]
T, S = len(PROTO["tasks"]), len(PROTO["initial_state_indices"])
LIFT_CM = 3.0
LABEL = {"orig": "training command", "grab": "grab / put", "para1": "place ... onto", "para2": "find, then move",
         "endstate": "goal-only command", "wish": "goal-only wish", "wish_steps": "wish + steps", "empty": "empty"}


def record(t, s, c):
    if t < 3 and c in EXISTING:
        path = ROOT / EXISTING[c].format(t=t, s=s) / "result.json"
        source = "reused"
    else:
        path = HERE / "results" / f"task{t}_state{s:02}_{c}" / "result.json"
        source = "new"
    if not path.is_file():
        return None
    r = json.loads(path.read_bytes())
    if r.get("status") != "complete":
        return None
    prompt = r.get("prompt", r.get("full_prompt"))
    if prompt != PROTO["template"].format(instruction=PROTO["tasks"][t]["instructions"][c]):
        raise ValueError(f"Prompt mismatch for task {t} start {s} {c}")
    return dict(task=t, start=s, cond=c, source=source, success=bool(r["success"]), steps=int(r["steps"]),
                lift=r.get("target_max_lift_cm"), other=r.get("other_bowl_on_plate", r.get("other_on_plate")),
                image=r["initial_image_sha256"], sim=r["initial_sim_state_sha256"], wall=r.get("wall_seconds"),
                path=path.parent.relative_to(ROOT).as_posix())


def mcnemar(a, b):
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(n10, n01), n, 0.5))
    return n10, n01, p


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def boot(Y, stat, reps=5000, seed=7):
    """Resample starts within each task (stratified, paired across wordings)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        idx = [rng.integers(0, len(rows), len(rows)) for rows in Y]
        out.append(stat([rows[i] for rows, i in zip(Y, idx)]))
    return np.percentile(out, [2.5, 97.5], axis=0)


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def rouge_l(a, b):
    x, y = words(a), words(b)
    if not x or not y:
        return 0.0
    dp = np.zeros((len(x) + 1, len(y) + 1), int)
    for i in range(len(x)):
        for j in range(len(y)):
            dp[i + 1, j + 1] = dp[i, j] + 1 if x[i] == y[j] else max(dp[i, j + 1], dp[i + 1, j])
    lcs = dp[-1, -1]
    p, r = lcs / len(x), lcs / len(y)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def main():
    OUT.mkdir(exist_ok=True)
    recs = {(t, s, c): record(t, s, c) for t in range(T) for s in range(S) for c in CONDS}
    have = sum(v is not None for v in recs.values())
    complete = [(t, s) for t in range(T) for s in range(S) if all(recs[t, s, c] for c in CONDS)]
    for t, s in complete:
        if len({(recs[t, s, c]["image"], recs[t, s, c]["sim"]) for c in CONDS}) != 1:
            raise ValueError(f"Wordings for task {t} start {s} did not share one initial scene")
    with (OUT / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["task", "start", "cond", "source", "success", "steps", "lift", "other", "wall", "path"])
        w.writeheader()
        for v in recs.values():
            if v:
                w.writerow({k: v[k] for k in w.fieldnames})
    if not complete:
        print(f"records {have}; no start has all {len(CONDS)} wordings yet")
        for c in CONDS:
            got = [v for (t, s, cc), v in recs.items() if cc == c and v]
            print(f"  {c:10s} {sum(v['success'] for v in got)}/{len(got)}")
        return
    by_task = [[s for (tt, s) in complete if tt == t] for t in range(T)]
    tasks_used = [t for t in range(T) if by_task[t]]
    # Y[t] : array (starts, conds) of 0/1 success; L[t]: lifted >= 3 cm
    Y = [np.array([[recs[t, s, c]["success"] for c in CONDS] for s in by_task[t]], bool) for t in tasks_used]
    L = [np.array([[(recs[t, s, c]["lift"] or 0) >= LIFT_CM for c in CONDS] for s in by_task[t]], bool)
         for t in tasks_used]
    Yall, Lall = np.concatenate(Y), np.concatenate(L)
    n = len(Yall)
    ci = boot(Y, lambda ys: np.concatenate(ys).mean(0))
    rates = {c: dict(successes=int(Yall[:, i].sum()), n=n, rate=float(Yall[:, i].mean()),
                     ci95=[float(ci[0][i]), float(ci[1][i])],
                     lifted=int(Lall[:, i].sum()), failed_after_lift=int((Lall[:, i] & ~Yall[:, i]).sum()),
                     failed_without_lift=int((~Lall[:, i] & ~Yall[:, i]).sum()),
                     other_bowl_on_plate=int(sum(bool(recs[t, s, c]["other"]) for t, s in complete)))
             for i, c in enumerate(CONDS)}
    per_task = {c: [int(sum(recs[t, s, c]["success"] for s in by_task[t])) for t in range(T)] for c in CONDS}
    K = {c: i for i, c in enumerate(CONDS)}
    fam = PROTO["planned_analysis"]["family"]
    tests = []
    for a, b in fam:
        n10, n01, p = mcnemar(Yall[:, K[a]], Yall[:, K[b]])
        d_ci = boot(Y, lambda ys, a=a, b=b: np.concatenate(ys)[:, K[a]].mean() - np.concatenate(ys)[:, K[b]].mean())
        tests.append(dict(a=a, b=b, a_only=n10, b_only=n01, p=p, diff=float(Yall[:, K[a]].mean() - Yall[:, K[b]].mean()),
                          diff_ci95=[float(d_ci[0]), float(d_ci[1])]))
    for tst, adj in zip(tests, holm(np.array([x["p"] for x in tests]))):
        tst["p_holm"] = float(adj)

    def eff(ys, a, b):
        y = np.concatenate(ys)
        return y[:, K[a]].mean() - y[:, K[b]].mean()
    factorial = {}
    for name, (a, b, c2, d) in {"steps": ("orig", "endstate", "wish_steps", "wish"),
                                "command_form": ("orig", "wish_steps", "endstate", "wish")}.items():
        f = lambda ys, a=a, b=b, c2=c2, d=d: (eff(ys, a, b) + eff(ys, c2, d)) / 2
        lo, hi = boot(Y, f)
        factorial[name] = dict(within_first=float(eff(Y, a, b)), within_second=float(eff(Y, c2, d)),
                               average=float(f(Y)), ci95=[float(lo), float(hi)])
    # Reproduction of earlier tasks 0-2 rollouts with the new runner
    repro = []
    for t in range(3):
        for s in range(S):
            new = HERE / "results" / f"task{t}_state{s:02}_orig"
            if (new / "result.json").is_file() and recs[t, s, "orig"]:
                a = json.loads((new / "result.json").read_bytes())
                old_actions = ROOT / recs[t, s, "orig"]["path"] / "executed_actions.npy"
                same = (np.load(new / "executed_actions.npy").tobytes() == np.load(old_actions).tobytes())
                repro.append(dict(task=t, start=s, same_outcome=a["success"] == recs[t, s, "orig"]["success"],
                                  same_actions=bool(same)))
    # Task 4 was rerun with a fresh scene per rollout. First-run rollouts whose scene was not shifted (same hashes)
    # must reproduce exactly.
    rerun = []
    for old in sorted((HERE / "results_superseded" / "task4_shared_env").glob("task4_state*")):
        new = HERE / "results" / old.name
        if (old / "result.json").is_file() and (new / "result.json").is_file():
            a, b = json.loads((old / "result.json").read_bytes()), json.loads((new / "result.json").read_bytes())
            if (a["initial_image_sha256"], a["initial_sim_state_sha256"]) == (
                    b["initial_image_sha256"], b["initial_sim_state_sha256"]):
                rerun.append(np.load(old / "executed_actions.npy").tobytes()
                             == np.load(new / "executed_actions.npy").tobytes())
    # Text analysis: lexical overlap with the training command, and OpenVLA's own state (if probed)
    lex = {c: [rouge_l(PROTO["tasks"][t]["instructions"][c], PROTO["tasks"][t]["instructions"]["orig"])
               for t in range(T)] for c in CONDS}
    probe = {}
    pdir = OUT / "probe"
    if (pdir / "index.json").is_file():
        for row in json.loads((pdir / "index.json").read_bytes()):
            t, s = row["task_id"], row["initial_state_index"]
            if (t, s) in complete and (row["initial_image_sha256"], row["initial_sim_state_sha256"]) != (
                    recs[t, s, "orig"]["image"], recs[t, s, "orig"]["sim"]):
                raise ValueError(f"Probe frame for task {t} start {s} is not the rollouts' initial scene")
        for key in ("last", "middle", "textmean"):
            cos = np.full((T, S, len(CONDS)), np.nan)
            for t in range(T):
                for s in range(S):
                    z = np.load(pdir / f"task{t}_state{s:02}.npz")
                    assert list(z["conditions"]) == CONDS
                    h = z[key] / np.linalg.norm(z[key], axis=1, keepdims=True)
                    cos[t, s] = h @ h[K["orig"]]
            probe[key] = cos
    cells = []
    for t in tasks_used:
        for c in CONDS:
            if c in ("orig", "empty"):
                continue
            row = dict(task=t, cond=c, success=float(np.mean([recs[t, s, c]["success"] for s in by_task[t]])),
                       rouge_l=lex[c][t])
            for key, cos in probe.items():
                row[f"cos_{key}"] = float(np.nanmean(cos[t, by_task[t], K[c]]))
            cells.append(row)
    corr = {}
    for key in ["rouge_l"] + [f"cos_{k}" for k in probe]:
        rho, p = spearmanr([r[key] for r in cells], [r["success"] for r in cells])
        corr[key] = dict(spearman_rho=float(rho), p=float(p), cells=len(cells))
    summary = dict(records=have, complete_starts=len(complete), starts_per_task=[len(b) for b in by_task],
                   rates=rates, per_task_successes=per_task, tests=tests, factorial=factorial,
                   reproduction=dict(checked=len(repro), same_outcome=sum(r["same_outcome"] for r in repro),
                                     same_actions=sum(r["same_actions"] for r in repro)),
                   task4_rerun=dict(unshifted_first_run=len(rerun), same_actions=int(sum(rerun))),
                   lexical_rouge_l=lex, cells=cells, correlations=corr,
                   mean_wall_seconds=float(np.mean([v["wall"] for v in recs.values() if v and v["wall"]])))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    figures(rates, cells, probe, n, per_task)
    latex(summary, n)
    print(f"records {have}, complete starts {len(complete)} ({[len(b) for b in by_task]})")
    for c in sorted(CONDS, key=lambda c: -rates[c]["rate"]):
        r = rates[c]
        print(f"{c:10s} {r['successes']:3d}/{n} {100*r['rate']:5.1f}% CI [{100*r['ci95'][0]:.1f}, {100*r['ci95'][1]:.1f}]"
              f"  lifted {r['lifted']:3d}  fail-after-lift {r['failed_after_lift']:3d}  other-bowl {r['other_bowl_on_plate']}"
              f"  per-task {per_task[c]}")
    for x in tests:
        print(f"{x['a']:>10s} vs {x['b']:<10s} {x['a_only']:3d}:{x['b_only']:<3d} diff {100*x['diff']:+.1f} "
              f"[{100*x['diff_ci95'][0]:+.1f}, {100*x['diff_ci95'][1]:+.1f}]  p={x['p']:.2g} holm={x['p_holm']:.2g}")
    print("factorial", json.dumps(factorial))
    print("reproduction", summary["reproduction"], "task-4 rerun", summary["task4_rerun"],
          "correlations", json.dumps(corr))


MACRO = {"orig": "Orig", "grab": "Grab", "para1": "ParaA", "para2": "ParaB", "endstate": "End", "wish": "Wish",
         "wish_steps": "WishSteps", "empty": "Empty"}


def latex(summary, n):
    """Numbers for the report as LaTeX macros, so the text always matches summary.json."""
    def pct(x):
        return f"{100 * x:.0f}"

    def pval(p):
        return "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")

    def signed(x):
        return f"{100 * x:+.0f}".replace("-", "$-$")
    lines = [f"\\newcommand{{\\Nstarts}}{{{n}}}", f"\\newcommand{{\\Ntasks}}{{{sum(1 for k in summary['starts_per_task'] if k)}}}"]
    for c, m in MACRO.items():
        r = summary["rates"][c]
        lines += [f"\\newcommand{{\\s{m}}}{{{r['successes']}}}", f"\\newcommand{{\\r{m}}}{{{pct(r['rate'])}}}",
                  f"\\newcommand{{\\ci{m}}}{{[{pct(r['ci95'][0])}, {pct(r['ci95'][1])}]}}",
                  f"\\newcommand{{\\lift{m}}}{{{r['lifted']}}}", f"\\newcommand{{\\liftfail{m}}}{{{r['failed_after_lift']}}}",
                  f"\\newcommand{{\\nolift{m}}}{{{r['failed_without_lift']}}}",
                  f"\\newcommand{{\\fail{m}}}{{{r['n'] - r['successes']}}}",
                  f"\\newcommand{{\\other{m}}}{{{r['other_bowl_on_plate']}}}",
                  f"\\newcommand{{\\pt{m}}}{{{', '.join(map(str, summary['per_task_successes'][c]))}}}"]
    worded = [c for c in MACRO if c != "empty"]
    lines += [f"\\newcommand{{\\otherWorded}}{{{sum(summary['rates'][c]['other_bowl_on_plate'] for c in worded)}}}",
              f"\\newcommand{{\\Nworded}}{{{len(worded) * n}}}"]
    rows = []
    for x in summary["tests"]:
        a, b = MACRO[x["a"]], MACRO[x["b"]]
        p_text = "$p<0.001$" if x["p_holm"] < 0.001 else f"$p={pval(x['p_holm'])}$"
        lines += [f"\\newcommand{{\\d{a}{b}}}{{{signed(x['diff'])}}}", f"\\newcommand{{\\p{a}{b}}}{{{pval(x['p_holm'])}}}",
                  f"\\newcommand{{\\pe{a}{b}}}{{{p_text}}}",
                  f"\\newcommand{{\\disc{a}{b}}}{{{x['a_only']}:{x['b_only']}}}",
                  f"\\newcommand{{\\ad{a}{b}}}{{{100 * abs(x['diff']):.0f}}}"]
        rows.append(f"{LABEL[x['a']]} vs.\\ {LABEL[x['b']]} & {signed(x['diff'])} & "
                    f"[{signed(x['diff_ci95'][0])}, {signed(x['diff_ci95'][1])}] & {x['a_only']}:{x['b_only']} & "
                    f"{pval(x['p_holm'])} \\\\")
    for name, m in (("steps", "Steps"), ("command_form", "Form")):
        f = summary["factorial"][name]
        lines += [f"\\newcommand{{\\fac{m}}}{{{signed(f['average'])}}}",
                  f"\\newcommand{{\\fac{m}CI}}{{[{signed(f['ci95'][0])}, {signed(f['ci95'][1])}]}}",
                  f"\\newcommand{{\\fac{m}A}}{{{signed(f['within_first'])}}}",
                  f"\\newcommand{{\\fac{m}B}}{{{signed(f['within_second'])}}}"]
    rep = summary["reproduction"]
    lines += [f"\\newcommand{{\\repN}}{{{rep['checked']}}}", f"\\newcommand{{\\repSame}}{{{rep['same_actions']}}}",
              f"\\newcommand{{\\repOutcome}}{{{rep['same_outcome']}}}",
              f"\\newcommand{{\\rerunN}}{{{summary['task4_rerun']['unshifted_first_run']}}}",
              f"\\newcommand{{\\rerunSame}}{{{summary['task4_rerun']['same_actions']}}}"]
    for key, m in (("rouge_l", "Rouge"), ("cos_last", "CosLast"), ("cos_middle", "CosMid"), ("cos_textmean", "CosText")):
        cr = summary["correlations"].get(key)
        if cr:
            lines += [f"\\newcommand{{\\rho{m}}}{{{cr['spearman_rho']:.2f}}}".replace("-", "$-$"),
                      f"\\newcommand{{\\prho{m}}}{{{pval(cr['p'])}}}", f"\\newcommand{{\\cells}}{{{cr['cells']}}}" if m == "Rouge" else ""]
    lines.append("\\newcommand{\\testrows}{%\n" + "\n".join(rows) + "}")
    (OUT / "numbers.tex").write_text("\n".join(l for l in lines if l) + "\n", encoding="utf-8")


INK, INK2, BLUE, ORANGE, AQUA, GREY = "#191919", "#666666", "#257de0", "#f47230", "#00b894", "#e6e6e6"


def figures(rates, cells, probe, n, per_task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": INK2})
    order = sorted(CONDS, key=lambda c: (-rates[c]["rate"], c != "orig"))  # best on top
    fig, (ax, hm) = plt.subplots(1, 2, figsize=(5.5, 2.35), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(order))
    succ = np.array([rates[c]["successes"] for c in order]) / n * 100
    lift = np.array([rates[c]["failed_after_lift"] for c in order]) / n * 100
    nol = np.array([rates[c]["failed_without_lift"] for c in order]) / n * 100
    kw = dict(height=0.72, edgecolor="white", linewidth=1.0)
    ax.barh(y, succ, color=BLUE, label="success", **kw)
    ax.barh(y, lift, left=succ, color=ORANGE, label="lifted, not placed", **kw)
    ax.barh(y, nol, left=succ + lift, color=GREY, label="never lifted", **kw)
    lo = np.array([rates[c]["ci95"][0] for c in order]) * 100
    hi = np.array([rates[c]["ci95"][1] for c in order]) * 100
    ax.errorbar(succ, y, xerr=[succ - lo, hi - succ], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    for i, c in enumerate(order):
        ax.text(102, i, f"{rates[c]['successes']}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [LABEL[c] for c in order])
    for t, c in zip(ax.get_yticklabels(), order):
        t.set_fontweight("bold" if c == "orig" else "normal")
    ax.set_xlim(0, 110)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"% of {n} matched starts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=3, fontsize=6.3, frameon=False,
              handlelength=1.0, columnspacing=0.8)
    M = np.array([per_task[c] for c in order], float)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9cc3f0", BLUE, "#0d3f7a"])
    hm.imshow(M, cmap=cmap, vmin=0, vmax=10, aspect="auto")
    for (r, k), v in np.ndenumerate(M):
        hm.text(k, r, f"{v:.0f}", ha="center", va="center", fontsize=6.3, color="white" if v >= 6 else INK)
    hm.set_xticks(range(T), [str(t) for t in range(T)])
    hm.set_yticks([])
    hm.set_xlabel("task (successes out of 10 starts)")
    for side in ("left", "bottom"):
        hm.spines[side].set_visible(False)
    hm.tick_params(length=0)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_success.pdf")
    fig.savefig(OUT / "fig_success.png", dpi=200)
    plt.close(fig)
    keys = ["rouge_l"] + (["cos_last"] if "last" in probe else [])
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.45), squeeze=False)
    group = {"grab": ("names both actions", BLUE), "wish_steps": ("names both actions", BLUE),
             "para1": ("names one action", ORANGE), "para2": ("names one action", ORANGE),
             "endstate": ("goal only", AQUA), "wish": ("goal only", AQUA)}
    marks = {"grab": "o", "wish_steps": "s", "para1": "^", "para2": "v", "endstate": "D", "wish": "P"}
    for ax, key in zip(axes[0], keys):
        for c, m in marks.items():
            pts = [(r[key], 100 * r["success"]) for r in cells if r["cond"] == c]
            if pts:
                ax.scatter(*zip(*pts), marker=m, s=16, color=group[c][1], edgecolor="white", linewidth=0.4,
                           alpha=0.9, label=f"{LABEL[c]} ({group[c][0]})")
        rho = spearmanr([r[key] for r in cells], [r["success"] for r in cells])[0]
        ax.set_title(f"Spearman $\\rho$ = {rho:.2f}", fontsize=7.5)
        ax.set_xlabel({"rouge_l": "word overlap with training command\n(ROUGE-L F1)",
                       "cos_last": "decision-state cosine similarity\nto training command"}[key], fontsize=7)
        ax.set_ylabel("success per task (%)")
        ax.set_ylim(-5, 105)
    if len(keys) == 1:
        axes[0][1].set_axis_off()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.3, frameon=False, handletextpad=0.2,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "fig_similarity.pdf")
    fig.savefig(OUT / "fig_similarity.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
