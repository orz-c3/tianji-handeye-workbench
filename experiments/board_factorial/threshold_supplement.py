"""Screen the stage-four supplement on the original 18 CRV + annealing baselines."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from .online_quality import HEADS, first_trigger
from .run import fingerprint, read
from .threshold_study import checked, load_runs, save


def rank_gates(traces, head, protocol):
    ranking = []
    for n, margin in product(protocol["minimum_scored_frames"], protocol[f"{head}_margins"]):
        gate = dict(min_samples=n, margin=margin)
        nodes, scores, lengths = [], [], []
        for trace in traces:
            node = first_trigger(trace, head, gate)
            future = [] if node is None else [row[head]["delta"] for row in trace[node:]
                                               if row[head]["delta"] is not None]
            nodes.append(node)
            lengths.append(len(future))
            scores.append(sum(future) / protocol["budget"])
        ranking.append(dict(gate=gate, mean_score=mean(scores), scores=scores, trigger_shots=nodes,
                            post_trigger_scored_frames=lengths))
    return sorted(ranking, key=lambda row: (-row["mean_score"], -row["gate"]["min_samples"],
                                            -row["gate"]["margin"]))


def make_rules(original, reference, rankings, protocol):
    rules = dict(original)
    purposes = {name: ["original"] for name in original}
    ref = original[reference]

    def add(name, p, r, purpose):
        value = dict(p=p, r=r)
        match = next((key for key, existing in rules.items() if existing == value), name)
        if match == name and name in rules and rules[name] != value:
            raise ValueError(f"Candidate name collision for {name}")
        rules[match] = value
        purposes.setdefault(match, []).append(purpose)

    sizes = protocol["minimum_scored_frames"]
    for head in HEADS:
        for n in sizes:
            if n != ref[head]["min_samples"]:
                gates = dict(ref)
                gates[head] = dict(ref[head], min_samples=n)
                add(f"supp_{head}_n{n}", **gates, purpose=f"{head} sample-count comparison")
    for n in sizes:
        if n < ref["p"]["min_samples"]:
            add(f"supp_both_n{n}", {**ref["p"], "min_samples": n}, {**ref["r"], "min_samples": n},
                "matched early sample counts")
    for margin in protocol["r_margins"]:
        if margin > ref["r"]["margin"]:
            add(f"supp_r_m{round(margin * 1000):03d}", ref["p"], dict(ref["r"], margin=margin),
                "r margin comparison")

    finalists = {}
    for head in HEADS:
        signatures = set()
        finalists[head] = []
        for row in rankings[head]:
            signature = tuple(row["trigger_shots"])
            if signature not in signatures:
                finalists[head].append(row["gate"])
                signatures.add(signature)
            if len(finalists[head]) == 2:
                break
        checked(len(finalists[head]), 2, f"Distinct {head} trigger signatures")
    for i, j in product(range(2), repeat=2):
        add(f"supp_rank_p{i+1}_r{j+1}", finalists["p"][i], finalists["r"][j],
            f"distinct-signature screening ranks p{i+1}/r{j+1}")
    return rules, purposes, finalists


def screen(trial, output):
    protocol_path = output / "protocol.json"
    protocol = read(protocol_path)
    parent = output.parent
    original = read(parent / "protocol.json")
    original_screen = read(parent / "screening.json")
    original_decision = read(parent / "decision.json")
    previous_rules = read(parent / "development_rules.json")
    reference = original_decision["development_name"]
    checked(previous_rules[reference], original_decision["rules"]["selected"], "Original reference rule")
    checked(previous_rules, original_screen["rules"], "Original candidate rules")
    acquisition_sha = fingerprint(trial / "online_protocol.json")
    for source in (original_screen, original_decision):
        checked(source["protocol_sha256"], fingerprint(parent / "protocol.json"), "Original protocol")
        checked(source["acquisition_sha256"], acquisition_sha, "Original acquisition")
    for field in ("scenes", "development_seeds", "validation_seeds", "target", "backend", "budget"):
        checked(protocol[field], original[field], field)

    inputs, traces = [], []
    for identity, runs in load_runs(trial, protocol, "development", {}):
        inputs.append(identity)
        traces.append([row["online"] for row in runs["baseline"]["rows"]])
    checked(inputs, original_screen["inputs"], "Original development baselines")
    ranking = {head: rank_gates(traces, head, protocol) for head in HEADS}
    for head in HEADS:
        for old in original_screen["ranking"][head]:
            current = next(row for row in ranking[head] if row["gate"] == old["gate"])
            checked(current, old, f"Reproduction of {head} {old['gate']}")
    rules, purposes, finalists = make_rules(previous_rules, reference, ranking, protocol)
    save(output / "screening.json", dict(protocol_sha256=fingerprint(protocol_path),
         acquisition_sha256=acquisition_sha, inputs=inputs, ranking=ranking, rules=rules, purposes=purposes,
         distinct_signature_finalists=finalists, original_reference=reference,
         original_decision_sha256=fingerprint(parent / "decision.json")))
    save(output / "development_rules.json", rules)
    print(f"{len(traces)} baselines; {len(ranking['p'])} p and {len(ranking['r'])} r thresholds; "
          f"{len(rules)} unique paired candidates including {len(previous_rules)} existing runs per block")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen(args.trial, args.output)
