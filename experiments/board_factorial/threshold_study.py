"""Screen paired p/r thresholds, freeze a candidate, and evaluate independent seeds."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata, t

from .online_quality import HEADS, candidate_rules, first_trigger
from .online_verify import check_gates
from .run import fingerprint, read, write


BASELINE = {"p": None, "r": None}
METRICS = ("translation_mm", "rotation_deg", "heldout_rmse_px")
CHECKPOINTS = (12, 24, 48)


def save(path, data):
    """Allow an interrupted stage to resume without replacing a previous decision."""
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Different result already exists at {path}")
    else:
        write(path, data)


def checked(signature, expected, label):
    if signature != expected:
        raise ValueError(f"{label}: expected {expected}, got {signature}")


def checked_holdout(directory):
    manifest = read(directory / "manifest.json")
    views = manifest["views"]
    ids = [v["id"] for v in views]
    checked(ids, list(range(6)), str(directory))
    checked(manifest["holdout_ids"], ids, str(directory))
    digest = sha256()
    for v in views:
        rgb_hash = fingerprint(directory / v["image"])
        checked(rgb_hash, v["rgb_sha256"], str(directory))
        digest.update(json.dumps([v["id"], v["q"], v["T_measured"]]).encode())
        digest.update(bytes.fromhex(rgb_hash))
    return digest.hexdigest()


def load_runs(trial, protocol, split, rules):
    budget = protocol["budget"]
    acquisition = read(trial / "online_protocol.json")
    backend = acquisition["backend"]
    robot = {}
    if "robot_version" in protocol:
        checked(acquisition["robot_version"], protocol["robot_version"], "Acquired robot version")
        robot = {k: acquisition[k] for k in ("robot_version", "model_id", "urdf_sha256")}
    for scene, seed in itertools.product(protocol["scenes"], protocol[split + "_seeds"]):
        directory = trial / scene / f"seed_{seed}"
        holdout = checked_holdout(directory / "holdout")
        runs = {}
        hashes = {}
        for name, rule in {"baseline": BASELINE, **rules}.items():
            path = directory / name / "run.json"
            run = read(path)
            method = "crv_board_pose_anneal" if name == "baseline" else "crv_board_pose_online_quality_anneal"
            for field, expected in dict(seed=seed, scene=scene, arm=name, method=method, budget=budget,
                                        backend=backend, rule=rule, holdout_sha256=holdout, **robot).items():
                checked(run[field], expected, f"{path} {field}")
            rows = run["rows"]
            checked(len(rows), budget, f"{path} length")
            checked(len({row["frame"] for row in rows}), budget, f"{path} distinct commands")
            triggers = check_gates(rows, rule)
            first = min((s + 1 for s in triggers.values() if s is not None and s < budget), default=None)
            checked(run["first_active_selection"], first, f"{path} first active")
            base = runs.get("baseline", run)
            checked(run["usable_holdout_ids"], base["usable_holdout_ids"], f"{path} held-out IDs")
            divergent = None
            for row, original in zip(rows, base["rows"], strict=True):
                shot = row["attempt"]
                frame = sha256(np.array(row["q"], dtype="<f8").tobytes()).hexdigest()[:32]
                checked(row["frame"], frame, f"{path} shot {shot}")
                if first is None or shot < first:
                    checked((frame, row["decision"], row["success"], row["corners"]),
                            (original["frame"], original["decision"], original["success"], original["corners"]),
                            f"{path} common stem at {shot}")
                if divergent is None and frame != original["frame"]:
                    divergent = shot
                for key in METRICS:
                    if row[key] is not None and not np.isfinite(row[key]):
                        raise ValueError(f"Invalid {key} at {path} shot {shot}")
            checked(run["first_different_selection"], divergent, f"{path} divergence")
            runs[name] = run
            hashes[name] = fingerprint(path)
        yield dict(scene=scene, seed=seed, holdout_sha256=holdout, run_sha256=hashes), runs


def screen(trial, protocol, output, provenance):
    ranking = {h: [] for h in HEADS}
    inputs = []
    traces = []
    for identity, runs in load_runs(trial, protocol, "development", {}):
        inputs.append(identity)
        traces.append([r["online"] for r in runs["baseline"]["rows"]])
    for head in HEADS:
        for gate in candidate_rules(head):
            timing = []
            trajectory_scores = []
            scored_after = []
            for trace in traces:
                node = first_trigger(trace, head, gate)
                timing.append(node)
                future = [] if node is None else [r[head]["delta"] for r in trace[node:]
                                                 if r[head]["delta"] is not None]
                trajectory_scores.append(sum(future) / protocol["budget"])
                scored_after.append(len(future))
            ranking[head].append(dict(gate=gate, mean_score=mean(trajectory_scores), scores=trajectory_scores,
                                      trigger_shots=timing, post_trigger_scored_frames=scored_after))
        ranking[head].sort(key=lambda r: (-r["mean_score"], -r["gate"]["min_samples"], -r["gate"]["margin"]))
    rules = {f"p{i + 1}_r{j + 1}": {"p": ranking["p"][i]["gate"], "r": ranking["r"][j]["gate"]}
             for i, j in itertools.product(range(2), repeat=2)}
    save(output / "screening.json", dict(**provenance, inputs=inputs, ranking=ranking, rules=rules))
    save(output / "development_rules.json", rules)


def endpoint(run, target):
    rows = run["rows"]
    def hit(row):
        return all(row[k] is not None and row[k] <= limit for k, limit in target.items())

    first = next((r["attempt"] for r in rows if hit(r)), None)
    checks = {str(n): {k: rows[n - 1][k] for k in METRICS} for n in CHECKPOINTS}
    return dict(first_hit=first, capped_shots=first if first is not None else len(rows) + 1,
                reached=first is not None, final_hit=hit(rows[-1]), checkpoints=checks,
                solved=rows[-1]["translation_mm"] is not None, usable_frames=sum(r["success"] for r in rows),
                trigger_shots=rows[-1]["online"]["triggered_at"], first_active=run["first_active_selection"],
                first_divergence=run["first_different_selection"])


def freeze(trial, protocol, output, provenance):
    screened = read(output / "screening.json")
    for k, v in provenance.items():
        checked(screened[k], v, f"Screening provenance {k}")
    rules = read(output / "development_rules.json")
    checked(rules, screened["rules"], "Screened candidate rules")
    arms = ["baseline", *rules]
    cells = []
    for identity, runs in load_runs(trial, protocol, "development", rules):
        reference = screened["inputs"][len(cells)]
        checked(identity["run_sha256"]["baseline"], reference["run_sha256"]["baseline"], "Screened baseline")
        summaries = {n: endpoint(runs[n], protocol["target"]) for n in arms}
        translations = [summaries[n]["checkpoints"]["48"]["translation_mm"] for n in arms]
        ranks = rankdata([np.inf if x is None else x for x in translations])
        for name, rank in zip(arms, ranks, strict=True):
            summaries[name]["final_translation_rank"] = float(rank)
        cells.append(dict(**identity, arms=summaries))
    table = {}
    for name in arms:
        results = [c["arms"][name] for c in cells]
        table[name] = dict(rule=rules.get(name, BASELINE), mean_capped_shots=mean(r["capped_shots"] for r in results),
                           reached=sum(r["reached"] for r in results), final_hits=sum(r["final_hit"] for r in results),
                           final_translation_rank=mean(r["final_translation_rank"] for r in results))
    eligible = [name for name in rules if table[name]["reached"] >= table["baseline"]["reached"]]
    exploratory = not eligible
    if exploratory:
        max_reached = max(table[n]["reached"] for n in rules)
        eligible = [name for name in rules if table[name]["reached"] == max_reached]
    selected = min(eligible, key=lambda n: (table[n]["mean_capped_shots"], -table[n]["final_hits"],
                                            table[n]["final_translation_rank"], n))
    frozen = {"selected": rules[selected]}
    save(output / "decision.json", dict(**provenance, development_name=selected, eligible=eligible,
                                        exploratory=exploratory, rules=frozen, table=table, cells=cells))
    save(output / "validation_rules.json", frozen)


def observed(values):
    present = [x for x in values if x is not None]
    return dict(n=len(present), total=len(values), missing=len(values) - len(present),
                mean=mean(present) if present else None)


def paired_metrics(a, b):
    return {k: b[k] - a[k] if b[k] is not None and a[k] is not None else None for k in METRICS}


def summarize(cells, budget):
    group = {}
    for arm in ("baseline", "selected"):
        rows = [c[arm] for c in cells]
        group[arm] = dict(reached=sum(r["reached"] for r in rows), reached_fraction=mean(r["reached"] for r in rows),
                          final_hits=sum(r["final_hit"] for r in rows), solved=sum(r["solved"] for r in rows),
                          mean_capped_shots=mean(r["capped_shots"] for r in rows),
                          pnp_success_fraction=sum(r["usable_frames"] for r in rows) / (len(rows) * budget),
                          checkpoints={str(n): {k: observed([r["checkpoints"][str(n)][k] for r in rows])
                                               for k in METRICS} for n in CHECKPOINTS})
    differences = {}
    for n in CHECKPOINTS:
        pairs = [paired_metrics(c["baseline"]["checkpoints"][str(n)], c["selected"]["checkpoints"][str(n)])
                 for c in cells]
        differences[str(n)] = {k: observed([pair[k] for pair in pairs]) for k in METRICS}
    seed_means = {str(s): mean(c["delta_capped_shots"] for c in cells if c["seed"] == s)
                  for s in sorted({c["seed"] for c in cells})}
    values = list(seed_means.values())
    avg = mean(values)
    radius = None if len(values) < 2 else float(t.ppf(.975, len(values) - 1) * np.std(values, ddof=1)
                                                 / np.sqrt(len(values)))
    group.update(blocks=len(cells), seeds=len(values), delta_capped_shots=avg, seed_mean_deltas=seed_means,
                 ci95=None if radius is None else [avg - radius, avg + radius], checkpoint_differences=differences,
                 outcome_counts=dict(improved=sum(c["delta_capped_shots"] < 0 for c in cells),
                                     tied=sum(c["delta_capped_shots"] == 0 for c in cells),
                                     worsened=sum(c["delta_capped_shots"] > 0 for c in cells)),
                 reached_fraction_difference=group["selected"]["reached_fraction"] - group["baseline"]["reached_fraction"],
                 trigger_shots={h: observed([c["selected"]["trigger_shots"][h] for c in cells]) for h in HEADS},
                 first_active=observed([c["selected"]["first_active"] for c in cells]),
                 first_divergence=observed([c["selected"]["first_divergence"] for c in cells]),
                 first_divergence_delta={k: observed([c["first_divergence_delta"][k] for c in cells])
                                         for k in METRICS})
    return group


def validate(trial, protocol, output, provenance):
    decision = read(output / "decision.json")
    for k, v in provenance.items():
        checked(decision[k], v, f"Frozen provenance {k}")
    rules = read(output / "validation_rules.json")
    checked(rules, decision["rules"], "Frozen rule")
    cells = []
    for identity, runs in load_runs(trial, protocol, "validation", rules):
        base = endpoint(runs["baseline"], protocol["target"])
        branch = endpoint(runs["selected"], protocol["target"])
        shot = branch["first_divergence"]
        delta = dict.fromkeys(METRICS)
        if shot is not None:
            delta = paired_metrics(runs["baseline"]["rows"][shot - 1], runs["selected"]["rows"][shot - 1])
        cells.append(dict(**identity, baseline=base, selected=branch, first_divergence_delta=delta,
                          delta_capped_shots=branch["capped_shots"] - base["capped_shots"]))
    by_scene = {s: summarize([c for c in cells if c["scene"] == s], protocol["budget"]) for s in protocol["scenes"]}
    save(output / "validation.json", dict(**provenance, rule=rules["selected"], cells=cells, by_scene=by_scene,
                                          total=summarize(cells, protocol["budget"]),
                                          exploratory=decision["exploratory"], decision_sha256=fingerprint(output / "decision.json")))


def main():
    stages = {"screen": screen, "freeze": freeze, "validate": validate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    for name in ("trial", "output", "protocol"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    trial_metadata = read(args.trial / "online_protocol.json")
    checked(protocol["budget"], 48, "Study budget")
    checked(trial_metadata["budget"], protocol["budget"], "Acquisition budget")
    checked(trial_metadata["backend"], protocol.get("backend", "isaac"), "Acquisition backend")
    for key in ("scenes", "development_seeds", "validation_seeds"):
        sequence = protocol[key]
        if not sequence or len(set(sequence)) != len(sequence):
            raise ValueError(f"Missing or duplicate protocol entries in {key}")
    if set(protocol["development_seeds"]).intersection(protocol["validation_seeds"]):
        raise ValueError("Development and validation seeds overlap")
    checked(set(protocol["target"]), {"translation_mm", "rotation_deg"}, "Target metrics")
    provenance = dict(protocol_sha256=fingerprint(args.protocol),
                      acquisition_sha256=fingerprint(args.trial / "online_protocol.json"))
    stages[args.stage](args.trial, protocol, args.output, provenance)
    print(f"Completed {args.stage} in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
