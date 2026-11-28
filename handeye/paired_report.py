"""Build offline Chinese reports from configured hand–eye calibration experiments."""
import argparse
import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.stats import spearmanr


from .experiment import BOARD_POSE_VARIANTS, DEFAULT_GRID_METHODS, GRID_METHODS
from .method_labels import CRV_LABELS, HISTORICAL_CENTER_LABELS
from experiments.board_factorial.policy import ANNEAL_METHODS, ONLINE_METHOD
LABELS = {
    "cvg25_grid": "CVG25 固定网格",
    "cvg25_nbv": "信息增益 NBV + CVG25",
    **CRV_LABELS,
    **HISTORICAL_CENTER_LABELS,
    "dvqf": "DVQF 板系多朝向",
    "cvg25_dvqf": "DVQF 评分 + CVG25",
    "information": "信息增益 NBV + Park–Martin",
    "diversity": "位姿多样性 + Park–Martin",
    "random": "随机选点 + Park–Martin",
    "custom": "我的选点策略 + Park–Martin",
}
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")
AXIS_LABELS = ("平移误差（mm）", "旋转误差（°）", "留出图重投影 RMSE（px）")
AUDIT_IMAGE = "候选增益检验.png"
REPORT = "实验报告.html"
COLORS = ("#566d82", "#00766b", "#b45424", "#7d4896")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_run(directory, method):
    files = [path for path in directory.glob(f"*_{method}/summary.json") if load(path)["method"] == method]
    if len(files) != 1:
        raise ValueError(f"Expected one completed {method} run in {directory}")
    folder = files[0].parent
    summary = load(files[0])
    with (folder / "curve.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [int(row["view_id"]) for row in rows]
    attempts = [int(row["attempt"]) for row in rows]
    if (len(set(ids)) != len(ids) or attempts != list(range(1, summary["budget"] + 1))
            or summary["successes"] != sum(row["success"] == "True" for row in rows)
            or summary["method"] != method):
        raise ValueError(f"Invalid acquisition sequence in {folder}")
    values = np.array([[float(row[k]) if row[k] else np.nan for k in METRICS] for row in rows])
    return summary, values, rows, folder


def first_hit(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0] + 1) if hits.size else None


def stats(data):
    if not len(data):
        return {"n": 0}
    return {"median": float(np.median(data)), "mean": float(np.mean(data)), "n": len(data)}


def _grid_pair(runs, budget, method):
    fixed, nbv = runs["cvg25_grid"], runs[method]
    fixed_ids, nbv_ids = ([int(r["view_id"]) for r in run[2]] for run in (fixed, nbv))
    prefix = next((i for i, row in enumerate(nbv[2]) if row["selection_phase"] != "bootstrap"), budget)
    if fixed_ids[:prefix] != nbv_ids[:prefix]:
        raise ValueError("两种网格方法初始化的点位不一致")
    if budget < 48:
        return None
    if fixed_ids != list(range(1000, 1048)) or sorted(nbv_ids) != fixed_ids:
        raise ValueError("完整网格点位或固定顺序与配置不一致")
    valid = [{r["view_id"] for r in run[2] if r["success"] == "True"} for run in (fixed, nbv)]
    if valid[0] != valid[1]:
        raise ValueError("两种方法对同一批网格观测的有效性判定不同")
    for key in ("reference_point_base", "T_gripper_camera", "depth_scale", "T_base_board"):
        a, b = fixed[0][key], nbv[0][key]
        if a is None and b is None:
            continue
        if a is None or b is None or not np.allclose(a, b, atol=1e-10, rtol=0):
            raise ValueError(f"同一批完整网格观测的终值不一致 {key}")
    if fixed[0]["T_gripper_camera"] is not None:
        return float(np.max(np.abs(np.array(fixed[0]["T_gripper_camera"]) - nbv[0]["T_gripper_camera"])))
    return None


def _selected_gain(rows):
    pairs = [(float(r["predicted_gain"]), float(r["heldout_reduction_px"])) for r in rows
             if r.get("predicted_gain") and r.get("heldout_reduction_px")]
    rho = None
    if len(pairs) >= 3:
        x, y = np.array(pairs).T
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            rho = float(spearmanr(x, y).statistic)
    first = next((int(r["attempt"]) for r in rows if r["selection_phase"] == "information_gain"), None)
    return dict(first_nbv_decision=first, selected_gain_count=len(pairs), selected_gain_spearman=rho)


def summarize(trial, config=None):
    config = config or {}
    methods = list(config.get("methods", DEFAULT_GRID_METHODS))
    seeds = config.get("seeds")
    if seeds is None:
        seeds = sorted(int(d.name.removeprefix("seed_")) for d in (trial / "runs").glob("seed_*") if d.is_dir())
    budget = config.get("budget")
    if not 1 <= len(methods) <= 4 or len(set(methods)) != len(methods) or any(m not in LABELS for m in methods):
        raise ValueError("报告需要一至四种不同的实验方法")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("报告需要至少一组结果，每组记录只能出现一次")

    pairs, all_curves = [], []
    planning_times = {m: [] for m in methods}
    for seed in seeds:
        directory = trial / "runs" / f"seed_{seed}"
        runs = {m: read_run(directory, m) for m in methods}
        primary = runs[methods[0]][0]
        if budget is None:
            budget = primary["budget"]
        for summary, _, _, folder in runs.values():
            if summary["budget"] != budget or summary["seed"] != seed:
                raise ValueError(f"与运行配置不一致 {folder}")
            if (set(summary["heldout_ids"]) != set(primary["heldout_ids"])
                    or summary["heldout_successes"] != primary["heldout_successes"]
                    or {r["id"] for r in summary["heldout_failures"]} != {r["id"] for r in primary["heldout_failures"]}):
                raise ValueError(f"配对方法的独立测试集不一致 {directory}")
        pair = dict(seed=seed, valid_holdout=primary["heldout_successes"], total_holdout=len(primary["heldout_ids"]))
        if "cvg25_grid" in runs:
            pair["valid_grid"] = runs["cvg25_grid"][0]["successes"]
        if "cvg25_nbv" in runs:
            pair.update(_selected_gain(runs["cvg25_nbv"][2]))
        if "cvg25_grid" in runs:
            for variant in GRID_METHODS:
                if variant in runs and variant != "cvg25_grid":
                    terminal_diff = _grid_pair(runs, budget, variant)
                    pair.setdefault("grid_terminal_max_abs_X", {})[variant] = terminal_diff
                    if variant == "cvg25_nbv":
                        pair["terminal_max_abs_X"] = terminal_diff
        curves = np.stack([run[1] for run in runs.values()])
        usable = np.isfinite(curves).all(axis=(0, 2))
        bootstrap = None
        for method, (summary, values, rows, folder) in runs.items():
            hit = (values[:, 0] <= .5) & (values[:, 1] <= .05)
            stable = np.logical_and.accumulate(hit[::-1])[::-1]
            pair[method] = dict(successes=summary["successes"], final={k: summary[k] for k in METRICS},
                                first_0_5mm_0_05deg=first_hit(hit),
                                stable_0_5mm_0_05deg=first_hit(stable), run_folder=folder.relative_to(trial).as_posix(),
                                mean_error_over_common_steps={k: float(values[usable, j].mean()) if usable.any() else None
                                                              for j, k in enumerate(METRICS)})
            if method in HISTORICAL_CENTER_LABELS:
                initial = [(r["view_id"], r["success"], r["fit_updated"]) for r in rows
                           if r["selection_phase"] == "geometric_bootstrap"]
                if bootstrap is not None and initial != bootstrap:
                    raise ValueError(f"同轮历史板心法的初始化观测不一致 {directory}")
                bootstrap = initial
            if method in (*HISTORICAL_CENTER_LABELS, *BOARD_POSE_VARIANTS):
                active = [r for r in rows if "bootstrap" not in r["selection_phase"]]
                times = [float(r["planning_ms"]) for r in active if r.get("planning_ms")]
                planning_times[method].extend(times)
                pair[method].update(active_attempts=len(active), active_successes=sum(
                    r["success"] == "True" for r in active), active_planning_ms=stats(times),
                    pool_setup_ms=summary.get("pool_setup_ms"))
        pairs.append(pair)
        all_curves.append(curves)
    data = np.stack(all_curves)
    checkpoints = {}
    for step in range(budget):
        values = data[:, :, step, :]
        common = values[np.isfinite(values).all(axis=(1, 2))]
        if len(common):
            entry = {m: dict(zip(METRICS, common[:, j].mean(axis=0).tolist())) for j, m in enumerate(methods)}
            entry["n"] = len(common)
            if len(methods) == 2:
                entry["secondary_lower"] = dict(zip(METRICS, (common[:, 1] < common[:, 0]-1e-8).sum(axis=0).tolist()))
                if tuple(methods) == DEFAULT_GRID_METHODS:
                    entry["nbv_lower"] = entry["secondary_lower"]
            checkpoints[step+1] = entry
    means = np.array([[[p[m]["mean_error_over_common_steps"][k] for k in METRICS] for m in methods] for p in pairs],
                     dtype=float)
    means = means[np.isfinite(means).all(axis=(1, 2))]
    result = dict(methods=methods, budget=budget, seeds=seeds, checkpoints=checkpoints, pairs=pairs,
                  mean_error_over_common_steps={m: {k: float(means[:, i, j].mean()) if len(means) else None
                                                for j, k in enumerate(METRICS)} for i, m in enumerate(methods)})
    for m in methods:
        if m in (*HISTORICAL_CENTER_LABELS, *BOARD_POSE_VARIANTS):
            entries = [p[m] for p in pairs]
            result.setdefault("acquisition", {})[m] = dict(
                successes=sum(entry["successes"] for entry in entries), attempts=budget * len(entries),
                active_attempts=sum(entry["active_attempts"] for entry in entries),
                active_successes=sum(entry["active_successes"] for entry in entries),
                active_planning_ms=stats(planning_times[m]),
                pool_setup_ms=stats([entry["pool_setup_ms"] for entry in entries if entry["pool_setup_ms"] is not None]))
    if len(methods) == 2:
        result["seeds_with_lower_mean_path_error"] = dict(zip(METRICS, (means[:, 1] < means[:, 0]).sum(axis=0).tolist()))
    for key in ("first_0_5mm_0_05deg", "stable_0_5mm_0_05deg"):
        result[key] = {m: stats([p[m][key] for p in pairs if p[m][key] is not None]) for m in methods}
    if "cvg25_nbv" in methods:
        correlations = [p["selected_gain_spearman"] for p in pairs if p["selected_gain_spearman"] is not None]
        result["selected_gain_mean_within_run_spearman"] = float(np.mean(correlations)) if correlations else None
    (trial / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return data, result


def curve_name(budget):
    return f"{budget}点精度曲线.png"


def _tick_steps(budget):
    return sorted(set(np.maximum(1, np.rint(np.linspace(0, budget, min(6, budget) + 1)[1:]).astype(int)).tolist()))


def plot(trial, data, result, audit=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), layout="constrained")
    budget = result["budget"]
    methods = result["methods"]
    steps = np.arange(1, budget + 1)
    for k, (ax, title) in enumerate(zip(axes, AXIS_LABELS)):
        for j, method in enumerate(methods):
            samples = data[:, j, :, k]
            available = np.isfinite(samples).any(axis=0)
            avg, lower, upper = np.full((3, budget), np.nan)
            if available.any():
                measured = samples[:, available]
                avg[available] = np.nanmean(measured, axis=0)
                lower[available], upper[available] = np.nanpercentile(measured, [25, 75], axis=0)
            color = COLORS[j]
            if len(data) > 1:
                ax.fill_between(steps, lower, upper, color=color, alpha=.13, linewidth=0)
            ax.plot(steps, avg, label=LABELS[method], color=color, lw=2, ls=("--", "-", "-.", ":")[j] if len(methods) > 1 else "-",
                    marker="o", markersize=2.5)
        samples = data[:, :, :, k]
        finite = samples[np.isfinite(samples)]
        if not finite.size:
            ax.text(.5, .5, "当前预算内尚无可评估数值", ha="center", transform=ax.transAxes)
        if finite.size and np.all(finite > 0):
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            ticks = [v for v in (.01, .02, .03, .05, .1, .15, .2, .3, .5, 1, 2, 3, 5) if lo < v < hi]
            if ticks:
                ax.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
        ax.set(xlabel="累计拍摄次数", ylabel=title, xticks=_tick_steps(budget), xlim=(.7, budget+.3))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    curve_title = f"{len(data)} 组平均误差与四分位区间" if len(data) > 1 else "每次选点后的误差"
    fig.suptitle(f"{budget} 点手眼标定   |   {curve_title}", fontsize=15)
    fig.savefig(trial / curve_name(budget), dpi=165)
    plt.close(fig)
    if not audit or not audit["states"]:
        return
    colors = COLORS

    fig, axes = plt.subplots(1,3,figsize=(12.6,4.1),layout="constrained")
    by_seed = {seed: [s for s in audit["states"] if s["seed"] == seed] for seed in result["seeds"]}
    stages = [0, round(budget / 3), round(2 * budget / 3)]
    used = set()
    for ax, stage in zip(axes, stages):
        title = "首次主动选点" if stage == 0 else f"最接近第 {stage} 次拍摄前"
        nearest = [min(group, key=lambda s: abs(s["attempt"] - stage)) for group in by_seed.values() if group]
        states = [s for s in nearest if (s["seed"], s["attempt"]) not in used]
        used.update((s["seed"], s["attempt"]) for s in states)
        rhos = [s["with_failures"]["spearman"] for s in states if s["with_failures"]["spearman"] is not None]
        rho = f"{np.mean(rhos):.2f}" if rhos else "无有效相关系数"
        rows = [r for s in states for r in s["candidates"] if r["predicted_gain"] is not None and r["heldout_reduction_px"] is not None]
        for valid, mark, color, label in [(True,"o",colors[1],"有效板心"),(False,"x",colors[0],"采图失败")]:
            samples = [r for r in rows if r["observation_usable"] == valid]
            ax.scatter([r["predicted_gain"] for r in samples],[r["heldout_reduction_px"] for r in samples],
                       s=12,alpha=.5,marker=mark,color=color,label=label)
        ax.axhline(0,lw=.7,color=colors[0])
        correlation_label = "平均 ρ" if len(result["seeds"]) > 1 else "ρ"
        ax.set(title=f"{title}  |  {correlation_label} = {rho}", xlabel="拍摄前的预测信息增益（nat）")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("增加一帧后的留出误差下降量（px）")
    axes[0].legend(frameon=False)
    fig.suptitle("同一标定状态下比较实际采过的剩余候选   |   负值表示误差上升",fontsize=15)
    fig.savefig(trial/AUDIT_IMAGE,dpi=165)
    plt.close(fig)


def _format(value, precision=3):
    return "—" if value is None else f"{value:.{precision}f}"


def _median_text(values):
    return f"{values['median']:g}" if values["n"] else "—"


def _link(path, label):
    url = path if path.startswith("file:///") else quote(path, safe="/:")
    return f'<a href="{html.escape(url)}">{html.escape(label)}</a>'


def _table(headings, rows):
    head = "".join(f"<th>{v}</th>" for v in headings)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _write_report(trial, result, audit, config):
    rounds = len(result["pairs"])
    methods = result["methods"]
    budget = result["budget"]
    names = [LABELS[m] for m in methods]
    source = {"isaac-live": "Isaac 重新采集", "replay": "回放已有图库", "pinhole": "快速针孔仿真"}.get(
        config.get("backend"), "历史实验记录")
    comparison_type = {1: "单方法", 2: "配对", 3: "三方法配对", 4: "四方法配对"}[len(methods)]
    title = f"{budget} 点手眼标定{comparison_type}实验报告"
    roles = ["主方法", "副方法", "第三方法", "第四方法"]
    labels = "　·　".join(f"{role}　{name}" for role, name in zip(roles, names))
    picture = curve_name(budget)
    summary_rows = []
    accuracy_rows = []
    for m, name in zip(methods, names):
        valid = sum(p[m]["successes"] for p in result["pairs"])
        values = []
        for k in METRICS:
            measured = [p[m]["final"][k] for p in result["pairs"] if p[m]["final"][k] is not None]
            number = _format(np.mean(measured), 4 if k == "rotation_deg" else 3) if measured else "尚无估计"
            if rounds > 1 and measured:
                number += f"（{len(measured)} 组）"
            values.append(number)
        summary_rows.append([name, f"{valid}/{rounds * budget}", *values])
        hits = []
        for stat in ("first_0_5mm_0_05deg", "stable_0_5mm_0_05deg"):
            item = result[stat][m]
            hit = f"第 {_median_text(item)} 拍" if item["n"] else "未达标"
            if rounds > 1:
                hit += f"（{item['n']}/{rounds} 组）"
            hits.append(hit)
        accuracy_rows.append([name, *hits])
    summary_table = _table(["方法", "有效采图", *AXIS_LABELS], summary_rows)
    accuracy_table = _table(["方法", "首次达标", "从此持续达标"], accuracy_rows)
    planning_section = ""
    if result.get("acquisition"):
        planning_rows = []
        for m, entry in result["acquisition"].items():
            durations = entry["active_planning_ms"]
            planning_rows.append([LABELS[m], f"{entry['successes']}/{entry['attempts']}",
                                  f"{entry['active_successes']}/{entry['active_attempts']}",
                                  durations["n"], _format(durations.get("mean"), 1),
                                  _format(durations.get("median"), 1), _format(entry["pool_setup_ms"].get("mean"), 1)])
        planning_section = ("<h2>有效观测与规划耗时</h2><p>主动阶段从初始化后的第一次选点起计，"
                            "包含回退选择与随后检测失败的拍次。规划耗时覆盖每次选点计算。冻结候选池的初建耗时按轮单列。"
                            "回放耗时由本次回放环境重新测量。</p>" +
                            _table(["方法", "全程有效/尝试", "主动有效/尝试", "有计时的主动拍数", "每拍均值（ms）",
                                    "每拍中位数（ms）", "初建池均值（ms）"], planning_rows))
    by_step = []
    for step in _tick_steps(budget):
        cp = result["checkpoints"].get(step, {})
        for m, name in zip(methods, names):
            row = [step, name]
            if rounds > 1:
                row.append(cp.get("n", 0))
            row.extend(_format(cp.get(m, {}).get(k), 4 if k == "rotation_deg" else 3) for k in METRICS)
            by_step.append(row)
    checkpoint_table = _table(["累计拍数", "方法", *(["可评估组数"] if rounds > 1 else []), *AXIS_LABELS], by_step)
    run_rows = []
    for index, p in enumerate(result["pairs"], start=1):
        for m, name in zip(methods, names):
            entry = p[m]
            folder = entry["run_folder"]
            row = [f"第 {index} 组"] if rounds > 1 else []
            order_file = "decisions.jsonl" if (trial / folder / "decisions.jsonl").is_file() else "actions.json"
            row.extend([name, f"{entry['successes']}/{budget}", f"{p['valid_holdout']}/{p['total_holdout']}",
                        _link(f"{folder}/{order_file}", "逐拍选点"), _link(f"{folder}/curve.csv", "逐次指标"),
                        _link(f"{folder}/summary.json", "标定参数"), _link(f"{folder}/images", "采图")])
            run_rows.append(row)
    run_table = _table([*(["数据组"] if rounds > 1 else []), "方法", "有效采图", "有效测试图",
                        "算法选点顺序", "精度", "结果", "图像"], run_rows)
    gain = ""
    if "cvg25_nbv" in methods:
        count = sum(p["selected_gain_count"] for p in result["pairs"])
        rho = result["selected_gain_mean_within_run_spearman"]
        gain = "<h2>信息增益 NBV + CVG25 的预测增益与实际改善</h2>"
        if count:
            correlation = "各组可计算的 Spearman 相关系数均值" if rounds > 1 else "Spearman 相关系数"
            gain += (f"<p>主动选点中有 {count} 次同时记录了预测增益和留出误差变化。"
                     f"{correlation}为 {_format(rho)}。误差下降量按上一步减去本步计算。</p>")
        else:
            gain += "<p>本次预算内可同时评估预测增益和留出误差变化的选点为 0 次。</p>"
        if audit and audit["states"]:
            states = audit["states"]
            scored = sum(s.get("candidate_count", len(s["candidates"])) for s in states)
            observed = sum(len(s["candidates"]) for s in states)
            failed = sum(not c["observation_usable"] for s in states for c in s["candidates"])
            corr = audit["with_failures"]
            score = _format(corr["mean_within_state"]["spearman"])
            qualified = corr["states_with_correlation"]["spearman"]
            gain += (f"<p>另在 {len(states)} 个标定状态检验同一状态下的候选排序。剩余候选合计 {scored} 个，"
                     f"其中实际拍过的 {observed} 个进入检验，检测失败的 {failed} 个按零改善计。"
                     f"可计算相关性的 {qualified} 个状态的平均 Spearman 系数为 {score}。</p>"
                     f'<figure><a href="{AUDIT_IMAGE}"><img src="{AUDIT_IMAGE}" alt="同一状态下候选预测与实测收益散点图"></a></figure>')
    links = [_link("comparison.json", "完整统计")]
    if (trial / "run_config.json").is_file():
        links.append(_link("run_config.json", "运行配置与数据来源"))
    if audit is not None:
        links.append(_link("candidate_gain_audit.json", "逐候选检验数据"))
    bank_name = config.get("capture_root")
    bank = Path(bank_name) if bank_name else trial / "captures"
    if not bank.is_absolute():
        bank = trial / bank
    for index, record in enumerate(result["pairs"], start=1):
        key = f"seed_{record['seed']}"
        candidates = (bank, bank / key, bank / "captures" / key)
        group = next((path for path in candidates if (path / "manifest.json").is_file()), None)
        if group is not None:
            try:
                relative_bank = Path(os.path.relpath(group, trial)).as_posix()
            except ValueError:
                relative_bank = group.as_uri()
            label = f"第 {index} 组原始图库" if rounds > 1 else "原始图库"
            links.append(_link(relative_bank, label))
    raw_links = "　·　".join(links)
    if config.get("backend") == "pinhole":
        reproduce = "在实验台选择快速针孔仿真，使用相同的预算和方法。"
    else:
        reproduce = "在实验台选择回放，打开对应数据组的图库，使用相同的预算和方法。"
    scheme = "同一组内，各方法使用同一批留出测试图。" if len(methods) > 1 else ""
    grid_names = [LABELS[m] for m in methods if m in GRID_METHODS]
    if grid_names:
        scheme += f"{'、'.join(grid_names)}使用固定朝向的 48 点网格和 CVG25 求解器。"
        if len(grid_names) >= 2 and "cvg25_grid" in methods and budget == 48:
            scheme += "已核对完整网格的最终有效观测和标定参数。"
    if "dvqf" in methods:
        scheme += ("DVQF 根据各历史帧对候选相机位姿的末端预测分歧和近邻惩罚，在线生成多朝向指令。"
                   "与 CVG25 的整流程对比同时包含候选几何、初始化和求解器的差异。")
    if set(methods).intersection(HISTORICAL_CENTER_LABELS):
        scheme += ("历史板心法及其变体采用相同的三角形初始化，按板心像素与深度生成固定朝向的起始候选池，"
                   "用 CVG25 求解器估计手眼外参与深度倍率。")
    if set(methods).intersection({"crv2023_quality", "crv2023_quality_anneal"}):
        scheme += "质量评分以有效观测概率乘以采用角点定位协方差的七维信息增益。"
    if set(methods).intersection({"crv2023_anneal", "crv2023_quality_anneal"}):
        scheme += "退火从本拍网格最高分点出发，继续搜索连续像素与深度目标，并保留遇到的最高分可行位姿。"
    park_methods = [LABELS[m] for m in methods if m not in (*GRID_METHODS, *CRV_LABELS, *HISTORICAL_CENTER_LABELS, "dvqf")]
    if park_methods:
        scheme += f"{'、'.join(park_methods)}使用多朝向机械臂视点及 Park–Martin 求解器。"
    if "crv_board_pose" in methods:
        scheme += ("CRV 用多个 ChArUco 角点估计板位姿，并按预测可见角点对手眼外参的信息增益选择手腕位姿。"
                   "用 Park–Martin 求取初值后，联合优化全部已采角点的重投影误差，估计手眼外参和板在基座系中的位姿。"
                   "候选池含 48 个不同的机械臂位姿，48 拍耗尽候选后，选点顺序的效果应从中间预算比较。")
    if set(methods).intersection(BOARD_POSE_VARIANTS):
        scheme += ("多角点 CRV 变体共用 192 个多朝向候选，从可见 ChArUco 角点估计板位姿。"
                   "以 Park–Martin 初始化，再联合优化手眼外参与基座系板位姿，使已采角点的重投影误差最小。"
                   "这些方法均允许板边裁切。")
    if set(methods).intersection({"crv_board_pose_quality", "crv_board_pose_quality_anneal"}):
        scheme += "多角点质量评分用冻结模型预测有效观测概率与角点保留比例，按两者修正预期信息增益。"
    if ONLINE_METHOD in methods:
        scheme += ("在线质量评估每轮从零开始，按本轮拍前预测与实际观测的平方误差，"
                   "分别判断 PnP 成功率和成功帧角点检出比例何时参与下一拍评分。")
    if set(methods).intersection(ANNEAL_METHODS):
        scheme += "多角点退火从本拍最高分的离散候选出发，扰动七个关节搜索 32 步，采集最高分可行位姿。"
    source_text = f"{rounds} 组数据 · {source}" if rounds > 1 else source
    curve_caption = "横轴为算法已经选择的视点数，缺少估计的步骤留空。"
    final_text = "下表列出各方法最后一次拍摄后的误差。"
    threshold_text = "下表列出首次达标和持续达标的拍数。"
    if rounds > 1:
        curve_caption += "曲线为该步有估计的组别均值，阴影为第 25 至 75 百分位。"
        final_text = "下表列出最终误差的组间均值和可评估组数。"
        threshold_text = "下表列出达标组的拍数中位数，括号中为达标组数与总组数。"

    css = """
*{box-sizing:border-box} body{margin:0;background:#f1f4f3;color:#142d30;font:16px/1.6 "Source Sans 3","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:28px auto;padding:clamp(18px,4vw,56px);background:white;border-top:5px solid #08766c}
h1,h2,p{margin:0 0 .65em} h1{font-size:clamp(25px,4vw,39px);line-height:1.24;letter-spacing:-.03em}
h2{margin-top:1.7em;font-size:1.36rem} header{padding-bottom:18px;border-bottom:1px solid #d6e1e0}
em{font-style:normal;color:#456167} a{color:#02665c;text-underline-offset:3px} figure{margin:1rem 0}
img{max-width:100%;height:auto;display:block} figcaption,small{color:#486269}
.scroll{overflow:auto} table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #dce5e3} th{font-weight:600}
thead{background:#eef5f3} tr>:first-child{text-align:left} code{overflow-wrap:anywhere;white-space:normal}
@media print{body{background:white} main{margin:0;padding:0;border:0} h2{break-after:avoid} figure,table{break-inside:avoid}}
"""
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{css}</style></head><body><main><header><h1>{title}</h1>
<p>{labels}</p><em>{source_text} · 天机左腕相机</em></header>
<h2>精度曲线</h2>
<figure><a href="{picture}"><img src="{picture}" alt="平移、旋转和独立测试图误差随累计拍摄次数的变化"></a>
<figcaption>{curve_caption}</figcaption></figure>
<h2>完成 {budget} 次拍摄后的精度</h2><p>有效采图按检测结果统计，失败也占一次预算。{final_text}{scheme}</p>{summary_table}
<h2>达到精度门槛的拍数</h2>
<p>平移误差 ≤ 0.5 mm 且旋转误差 ≤ 0.05° 时记为达标。{threshold_text}</p>{accuracy_table}
{planning_section}
<h2>相同拍数下的误差</h2><p>三项误差在所选方法中均可计算时纳入比较。</p>{checkpoint_table}
{gain}
<h2>复现与逐次记录</h2><p>每个方法的采图预算为 {budget} 次。{reproduce}点击“逐拍选点”查看该方法实际使用的视点顺序。</p>
<p>{raw_links}</p>{run_table}</main></body></html>"""
    dest = trial / REPORT
    dest.write_text(page, encoding="utf-8")
    return dest


def generate_report(trial):
    """Write the accuracy curves, data summary, optional candidate audit figure and HTML."""
    trial = Path(trial).resolve()
    config_path = trial / "run_config.json"
    config = load(config_path) if config_path.is_file() else {}
    data, result = summarize(trial, config)
    audit_path = trial / "candidate_gain_audit.json"
    audit = load(audit_path) if "cvg25_nbv" in result["methods"] and audit_path.is_file() else None
    plot(trial, data, result, audit)
    return _write_report(trial, result, audit, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    print(generate_report(parser.parse_args().trial))

