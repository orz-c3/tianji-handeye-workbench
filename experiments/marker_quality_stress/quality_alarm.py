"""Held-out check of a post-PnP low-contrast / blurred-marker alarm."""
import argparse
from pathlib import Path

import numpy as np

from experiments.board_factorial.generalization_scene import SCENARIOS
from experiments.board_factorial.run import write
from experiments.marker_image_quality.model import FEATURES
from handeye.quality_alarm import low_features, measure
from handeye.vision import _board, cv2
from .check_images import frames
from .conditions import CONDITIONS, SEVERE, degrade


def collect(source, scenes, seeds, conditions):
    detector = cv2.aruco.CharucoDetector(_board())
    rows = {condition: [] for condition in conditions}
    for scene in scenes:
        for seed in seeds:
            for shot, original, pose in frames(source, scene, seed):
                for condition, observations in rows.items():
                    image = degrade(original, pose, condition, seed)
                    observations.append(dict(scene=scene, seed=seed, shot=shot["attempt"],
                                             frame=shot["frame"], **measure(image, detector)))
    return rows


def apply_rule(observations, bounds):
    for row in observations:
        weak = row["weak_scores"]
        row["low_features"] = low_features(weak, bounds)
        row["alarm"] = bool(row["low_features"]) if weak is not None else None


def summarize(rows):
    valid = sum(row["pnp"] for row in rows)
    scorable = [row for row in rows if row["alarm"] is not None]
    flagged = sum(row["alarm"] for row in scorable)
    return dict(images=len(rows), pnp_failed=len(rows)-valid, pnp_valid=valid,
                unscorable_after_pnp=valid-len(scorable), scorable=len(scorable),
                alarm_after_pnp=flagged, no_alarm_after_pnp=len(scorable)-flagged,
                alarm_fraction_among_scorable=flagged/len(scorable) if scorable else None,
                low_contrast=sum(FEATURES[0] in row["low_features"] for row in scorable),
                low_sharpness=sum(FEATURES[1] in row["low_features"] for row in scorable))


def paired(clean, degraded):
    counts = dict(both_scorable=0, clear_in_both=0, newly_flagged=0, cleared_alarm=0, flagged_in_both=0)
    for a, b in zip(clean, degraded, strict=True):
        if (a["scene"], a["seed"], a["frame"]) != (b["scene"], b["seed"], b["frame"]):
            raise ValueError("Mismatched source frames")
        if a["alarm"] is None or b["alarm"] is None:
            continue
        counts["both_scorable"] += 1
        if a["alarm"]:
            category = "flagged_in_both" if b["alarm"] else "cleared_alarm"
        else:
            category = "newly_flagged" if b["alarm"] else "clear_in_both"
        counts[category] += 1
    return counts


def run(source):
    dev = collect(source, ["baseline"], [1801, 1811, 1823], ["clean"])["clean"]
    bounds = np.quantile([r["weak_scores"] for r in dev if r["weak_scores"] is not None], .05, axis=0)
    apply_rule(dev, bounds)
    rows = collect(source, SCENARIOS, [1831, 1847, 1861], (*CONDITIONS, SEVERE))
    for observations in rows.values():
        apply_rule(observations, bounds)
    return dict(source=str(source), opencv=cv2.__version__, features=FEATURES[:2],
                rule="After a valid board PnP, take P10 across finite decoded known marker features. "
                     "Flag if either value is strictly below its P05 development-frame lower bound. "
                     "Zero evaluable markers after PnP gives a missing assessment. Undecoded regions "
                     "have no feature values. This diagnostic never changes selection or calibration.",
                lower_bounds=bounds.tolist(), development=dict(summary=summarize(dev), rows=dev),
                heldout=dict(totals={c: summarize(v) for c, v in rows.items()},
                             by_scene={s: {c: summarize([r for r in v if r["scene"] == s])
                                           for c, v in rows.items()} for s in SCENARIOS},
                             paired_with_original={c: paired(rows["clean"], v) for c, v in rows.items()},
                             rows=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/tianji/marker_image_quality/paired"))
    cli.add_argument("--output", type=Path, default=Path("benchmarks/tianji/marker_quality_stress/quality_alarm.json"))
    args = cli.parse_args()
    write(args.output, run(args.source))
