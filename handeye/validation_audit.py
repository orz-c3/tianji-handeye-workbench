"""Evaluate a frozen, pixel-based checkpoint choice against simulation truth."""
import math

from scipy.stats import spearmanr


def finite_value(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def rank_correlation(pairs):
    if len(pairs) < 3:
        return None
    pixels, errors = zip(*pairs)
    if len(set(pixels)) < 2 or len(set(errors)) < 2:
        return None
    return float(spearmanr(pixels, errors).statistic)


def audit_run(rows, selection):
    """Audit distinct, scoreable fits. Late correlation uses the second half of the budget."""
    if not selection or not rows:
        return None
    selected_attempt = int(selection["attempt"])
    last_attempt = int(rows[-1]["attempt"])
    candidates = []
    for row in rows:
        if str(row.get("fit_updated")).lower() != "true":
            continue
        pixels = finite_value(row.get("heldout_rmse_px"))
        if pixels is not None:
            candidates.append((int(row["attempt"]), pixels, row))

    result = {}
    for metric in ("translation_mm", "rotation_deg"):
        scored = []
        for attempt, pixels, row in candidates:
            error = finite_value(row.get(metric))
            if error is not None:
                scored.append((attempt, pixels, error))
        selected_error = next((error for attempt, _, error in scored if attempt == selected_attempt), None)
        if selected_error is None:
            return None
        best_attempt, _, best_error = min(scored, key=lambda item: (item[2], item[0]))
        result[metric] = {
            "n": len(scored),
            "rank": 1 + sum(error < selected_error for _, _, error in scored),
            "selected_error": selected_error,
            "final_error": finite_value(rows[-1].get(metric)),
            "best_attempt": best_attempt,
            "best_error": best_error,
            "excess_over_best": selected_error - best_error,
            "spearman": rank_correlation([(pixels, error) for _, pixels, error in scored]),
            "late_spearman": rank_correlation([(pixels, error) for attempt, pixels, error in scored
                                                if attempt > last_attempt / 2]),
        }
    return result
