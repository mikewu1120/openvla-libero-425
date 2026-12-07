"""Paired analysis of C1–C3 plus the published A1/A2 controls. No policy inference."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit, logsumexp
from scipy.stats import binomtest


TASKS = ("between_plate_ramekin", "next_to_ramekin", "table_center")
TASK_NAMES = ("盘子和小碟之间", "小碟旁", "桌子中央")
SOURCES = {"C0": "A1", "C1": "C1", "C2": "C2", "C3": "C3", "C4": "A2"}
CONTRASTS = (
    ("C0", "C3", "句型，均含原动作短语"),
    ("C2", "C4", "句型，均只给终点"),
    ("C0", "C2", "动作步骤，均为祈使句"),
    ("C0", "C1", "原动词与近义改写，均为含动作的祈使句"),
)
FACTOR_CELLS = ("C2", "C4", "C0", "C3")
BETA_NAMES = ("intercept_C2_task0", "wish_vs_imperative_given_endpoint",
              "explicit_vs_endpoint_given_imperative", "wish_x_explicit",
              "task1_vs_task0", "task2_vs_task0")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_outcomes(root):
    pinned = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    with (root / "supplement_ABC_conditions.csv").open(encoding="utf-8-sig", newline="") as f:
        conditions = {(r["task_key"], r["cond_id"]): r for r in csv.DictReader(f)}
    starts = []
    for task_id, task_key in enumerate(TASKS):
        for state in range(10):
            start_id = f"task{task_id}_state{state:02}"
            outcome = dict(task_id=task_id, task_key=task_key,
                           init_state_idx=state, start_id=start_id)
            hashes = None
            for cond, source in SOURCES.items():
                run_id = f"{start_id}_{source}"
                path = root / "results" / source[0] / run_id / "result.json"
                if not path.is_file():
                    raise ValueError(f"Missing published episode: {path}")
                r = json.loads(path.read_text(encoding="utf-8"))
                design = conditions[(task_key, source)]
                expected = dict(run_id=run_id, part=source[0], cond_id=source,
                                task_id=task_id, task_key=task_key, init_state_idx=state,
                                status="complete", endpoint="designated_bowl_on_plate",
                                template="orig", instruction=design["instruction"],
                                full_prompt=f"In: What action should the robot take to {design['model_instruction']}?\nOut:",
                                commit=pinned["commit"], evaluator_sha256=pinned["source_hashes"]["run.py"],
                                conditions_code_sha256=pinned["source_hashes"]["conditions.py"],
                                conditions_sha256=pinned["source_hashes"]["supplement_ABC_conditions.csv"])
                wrong = [field for field, value in expected.items() if r.get(field) != value]
                if wrong or type(r.get("success")) is not bool or r["bowl_on_plate"] is not r["success"]:
                    raise ValueError(f"Invalid {run_id}: {wrong} or success mismatch")
                current = (r["initial_image_sha256"], r["initial_sim_state_sha256"])
                if hashes is not None and hashes != current:
                    raise ValueError(f"Paired initial observation/state mismatch at {run_id}")
                hashes = current
                outcome[cond] = int(r["success"])
                outcome[f"{cond}_source"] = path.relative_to(root).as_posix()
            starts.append(outcome)
    return starts


def rate_rows(starts):
    rates = []
    for group in ("all", *TASKS):
        selected = [r for r in starts if group == "all" or r["task_key"] == group]
        for cond, source in SOURCES.items():
            k = sum(r[cond] for r in selected)
            rates.append(dict(task=group, condition=cond, source=source, success=k,
                              n=len(selected), rate=k / len(selected)))
    return rates


def paired_counts(starts, first, second):
    counts = {(a, b): sum(r[first] == a and r[second] == b for r in starts)
              for a in (0, 1) for b in (0, 1)}
    first_only, second_only = counts[1, 0], counts[0, 1]
    return dict(n=len(starts), both=counts[1, 1], first_only=first_only, second_only=second_only,
                neither=counts[0, 0], difference_first_minus_second_pp=100 * (first_only-second_only) / len(starts))


def primary_tests(starts):
    rows = []
    for first, second, question in CONTRASTS:
        counts = paired_counts(starts, first, second)
        n = counts["first_only"] + counts["second_only"]
        p = binomtest(counts["first_only"], n, 0.5, alternative="two-sided").pvalue if n else 1.0
        rows.append(dict(first=first, second=second, contrast=question, **counts, p_exact=float(p)))
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        previous = min(1.0, max(previous, (len(rows) - i) * row["p_exact"]))
        row.update(p_holm=previous, reject_at_0_05=previous <= 0.05)
    return rows


def model_design(starts):
    x, y = [], []
    for r in starts:
        features = []
        for cond in FACTOR_CELLS:
            wish, action = int(cond in {"C4", "C3"}), int(cond in {"C0", "C3"})
            features.append([1, wish, action, wish*action, int(r["task_id"] == 1), int(r["task_id"] == 2)])
        x.append(features)
        y.append([r[c] for c in FACTOR_CELLS])
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def fixed_effects_separated(x, y):
    # A direction with all signed margins nonnegative and positive total margin
    # certifies (quasi-)separation. Constant-outcome starts alone do not imply this.
    signed = x.reshape(-1, x.shape[-1]) * (2*y.ravel() - 1)[:, None]
    lp = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(signed)),
                 bounds=[(-1, 1)] * x.shape[-1], method="highs")
    if not lp.success:
        raise RuntimeError(f"Separation check failed: {lp.message}")
    return -lp.fun > 1e-7


def likelihood(x, y, order):
    """Return negative log likelihood and gradient after marginalizing each intercept."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    z, log_weight = np.sqrt(2) * nodes, np.log(weights / np.sqrt(np.pi))

    def objective(params):
        linear = (x @ params[:-1])[:, :, None] + params[-1] * z
        conditional_ll = np.where(y[:, :, None] == 1,
                                  -np.logaddexp(0, -linear), -np.logaddexp(0, linear))
        weighted = conditional_ll.sum(axis=1) + log_weight
        marginal = logsumexp(weighted, axis=1)
        posterior_weights = np.exp(weighted - marginal[:, None])
        residual = (y[:, :, None] - expit(linear)) * posterior_weights[:, None, :]
        d_beta = np.einsum("sk,skp->p", residual.sum(axis=2), x)
        d_sd = np.sum(residual * z)
        return -float(marginal.sum()), -np.r_[d_beta, d_sd]

    return objective


def fit_model(starts):
    x, y = model_design(starts)
    result = dict(formula="success ~ mood * action + task + (1 | task_and_state)",
                  reference="imperative with endpoint only (C2), between_plate_ramekin",
                  cells=list(FACTOR_CELLS), n_observations=int(y.size), n_starts=len(y),
                  all_success_starts=int(np.sum(y.sum(1) == 4)),
                  all_failure_starts=int(np.sum(y.sum(1) == 0)),
                  optimizer="marginal maximum likelihood, Gauss-Hermite quadrature, L-BFGS-B")
    if fixed_effects_separated(x, y):
        return dict(result, status="primary_tests_only",
                    reason="Fixed-effect predictors completely or quasi-completely separate the four-cell outcomes.")
    n_beta = x.shape[-1]
    bounds = [(None, None)] * n_beta + [(0, None)]
    options = dict(ftol=1e-13, gtol=1e-7, maxiter=400)
    obj = likelihood(x, y, 32)
    # Include an explicit zero-variance candidate because the score for SD at zero is always zero.
    fits = [minimize(obj, np.r_[np.zeros(n_beta), start_sd], jac=True, method="L-BFGS-B",
                     bounds=bounds, options=options) for start_sd in (0., 0.75, 2.)]
    good = [fit for fit in fits if fit.success and np.all(np.isfinite(fit.x))]
    if not good:
        return dict(result, status="primary_tests_only", reason="The marginal likelihood optimizer did not converge.")
    best = min(good, key=lambda fit: fit.fun)
    params = best.x
    # Agreement in integration orders avoids reporting coefficients from an under-resolved integral.
    previous = best.fun
    for order in (64, 128, 192):
        obj = likelihood(x, y, order)
        fit = minimize(obj, params, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
        if not fit.success or not np.all(np.isfinite(fit.x)):
            return dict(result, status="primary_tests_only", reason="Higher-order quadrature fit did not converge.")
        stable = abs(fit.fun - previous) < 1e-6 and np.max(np.abs(fit.x - params)) < 5e-4
        params, previous = fit.x, fit.fun
        if stable:
            break
    else:
        return dict(result, status="primary_tests_only", reason="Adaptive order check did not stabilize the numerical integral.")
    if np.max(np.abs(obj(params)[1])) > 1e-4:
        return dict(result, status="primary_tests_only", reason="Marginal score did not reach tolerance.")

    zero_variance = params[-1] < 1e-5
    size = n_beta if zero_variance else len(params)
    # Central differences of analytic scores give observed information. At SD=0 use
    # the identifiable fixed-effect block for the boundary fit.
    columns = []
    for i in range(size):
        h = 2e-4 * max(1., abs(params[i]))
        step = np.zeros(len(params))
        step[i] = h
        columns.append((obj(params + step)[1][:size] - obj(params - step)[1][:size]) / (2*h))
    info = np.column_stack(columns)
    info = (info + info.T) / 2
    if np.linalg.eigvalsh(info).min() <= 1e-8 or np.linalg.cond(info) > 1e9:
        return dict(result, status="primary_tests_only", reason="Information matrix is singular or ill-conditioned.")
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    coefficients = []
    for name, beta, error in zip(BETA_NAMES, params[:n_beta], se[:n_beta]):
        coefficients.append(dict(term=name, estimate=float(beta), se=float(error), odds_ratio=math.exp(beta),
                                 wald95_lower_or=math.exp(beta-1.95996398454*error),
                                 wald95_upper_or=math.exp(beta+1.95996398454*error)))
    return dict(result, status="fitted", random_intercept_sd=float(params[-1]),
                zero_variance_boundary=bool(zero_variance), log_likelihood=-float(previous),
                quadrature_order=order, coefficients=coefficients)


def format_report(rates, pairs, model):
    lines = ["# C 组：句型与动作信息", "",
             "三任务各 10 个固定起点，每个新增条件在每个起点跑一次。C1、C2、C3 共 90 轮；"
             "C0 和 C4 分别引用 A1 和 A2 的 30 个已有结果。下列成功均指原目标碗上盘。", "",
             "| 任务 | C0 原命令 | C1 动词改写 | C2 祈使＋终点 | C3 愿望＋动作 | C4 愿望＋终点 |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, name in zip(("all", *TASKS), ("全部", *TASK_NAMES)):
        cells = [f"{r['success']}/{r['n']}（{100*r['rate']:.1f}%）" for r in rates if r["task"] == group]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += ["", "## 四个预先指定的比较", "",
              "每对都取相同的 30 个起点。成功率差按前者减后者计算。精确 McNemar 是双侧检验，"
              "Holm 校正只覆盖预先指定的四对。两列单侧成功的起点数决定检验结果。", "",
              "| 对比 | 仅前者成功 | 仅后者成功 | 成功率差（百分点）| 精确 p | Holm p |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in pairs:
        lines.append(f"| {row['first']} 对 {row['second']} | {row['first_only']} | {row['second_only']} | "
                     f"{row['difference_first_minus_second_pp']:+.1f} | {row['p_exact']:.6g} | {row['p_holm']:.6g} |")
    significant = [f"{r['first']} {'高于' if r['difference_first_minus_second_pp'] > 0 else '低于'} {r['second']}"
                   for r in pairs if r["reject_at_0_05"]]
    lines += ["", ("以 Holm 校正后 0.05 为阈值，可检出的差异为" + "、".join(significant) + "。"
                   if significant else "四对比较在 Holm 校正后均未检出差异。"),
              "每格只有 30 个起点。同义、等效或模型使用某个内部机制的判断需要额外证据。", "",
              "C0 对 C3 在完整原动作短语前增加愿望句前缀；C2 对 C4 保留各自任务完全相同的指代短语和终点。"
              "原模板将愿望句紧接在英文 to 后，句型差异同时包含与模板衔接的语法差异。"
              "C0 对 C2 在桌心任务还将 from table center 改为 from the center of the table。"
              "C0 对 C1 保留各任务的原指代短语，替换抓取、放置的动词并改用 onto。", "",
              "## 补充模型", "",
              f"四格共 {model['n_observations']} 条结果，{model['n_starts']} 个任务与状态组合。"
              f"其中 {model['all_success_starts']} 个起点四格全成功，{model['all_failure_starts']} 个全失败。"]
    if model["status"] == "fitted":
        lines += ["", "随机截距逻辑回归以 C2、盘子和小碟之间为参考，交互项是愿望句相对祈使句的"
                  "动作效应优势比之比。区间为模型给出的近似 95% Wald 区间。"
                  f"起点随机截距标准差为 {model['random_intercept_sd']:.3f}。", "",
                  "| 效应 | log-odds 估计 | 优势比 | 95% 区间 |",
                  "|---|---:|---:|---:|"]
        for label, coefficient in zip(("参考组截距", "只给终点时，愿望句相对祈使句",
                                       "祈使句中，给动作相对只给终点", "句型与动作交互",
                                       "小碟旁相对参考任务", "桌心相对参考任务"), model["coefficients"]):
            lines.append(f"| {label} | {coefficient['estimate']:.3f} | {coefficient['odds_ratio']:.3f} | "
                         f"{coefficient['wald95_lower_or']:.3f}–{coefficient['wald95_upper_or']:.3f} |")
        if model["zero_variance_boundary"]:
            lines += ["", "随机截距方差估计在零边界，固定效应区间按该边界拟合计算。"]
    else:
        lines += ["", f"按规程只报告主要配对检验。模型诊断（英文）：{model['reason']}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    starts = read_outcomes(args.study_root)
    rates, pairs, model = rate_rows(starts), primary_tests(starts), fit_model(starts)
    scoped = []
    for group in TASKS:
        subset = [r for r in starts if r["task_key"] == group]
        for first, second, _ in CONTRASTS:
            scoped.append(dict(task=group, first=first, second=second, **paired_counts(subset, first, second)))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "C_by_start.csv", starts)
    csv_write(out / "C_success_rates.csv", rates)
    csv_write(out / "C_paired_tests.csv", pairs)
    csv_write(out / "C_paired_by_task.csv", scoped)
    (out / "C_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "C_report.md").write_text(format_report(rates, pairs, model), encoding="utf-8")
    print(f"Wrote C analysis for {len(starts)} paired starts to {out}. Mixed model: {model['status']}.")


if __name__ == "__main__":
    main()
