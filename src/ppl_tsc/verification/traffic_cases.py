"""Source-only boundary inputs and paired demand comparisons for the verifier."""

from copy import deepcopy
from itertools import zip_longest

from ppl_tsc.data.preparation import finite, need
from ppl_tsc.verification.semantics import STATS_KEYS, TOLERANCE

BINARY_KEYS = ("green_vehicle", "red_vehicle")


def _measurements(state, binary):
    if binary:
        return [state["binary_features"]]
    return [state["features_by_direction"][d] for d in state["controlled_directions"]]


def _cases(template, maxima, binary):
    """Treat waiting-time aliases as one field and leave phase metadata fixed."""
    groups = list(dict.fromkeys(STATS_KEYS.get(key, key) for key in maxima))
    count = len(_measurements(template, binary)) * len(groups)
    mixed = ["mixed_half", "mixed_half_reverse"] if count > 1 else []
    for name in ["all_zero", "all_max", *mixed, *groups]:
        changed = deepcopy(template)
        for index, fields in enumerate(_measurements(changed, binary)):
            for key in fields:
                group = STATS_KEYS.get(key, key)
                position = index * len(groups) + groups.index(group)
                if name == "all_zero":
                    fields[key] = 0.0
                elif name in mixed:
                    high = bool(position % 2) != (name == "mixed_half_reverse")
                    fields[key] = maxima[key] if high else 0.0
                elif name in ("all_max", group):
                    fields[key] = maxima[key]
        yield name if name not in groups else f"only_{name}_max", changed


def prepare_cases(validator):
    """Inspect the full rollout once, before evaluating or requesting any candidate."""
    binary = validator.action_mode == "binary_keep_switch"
    keys = BINARY_KEYS if binary else validator.actual_feature_keys
    need(bool(keys) and validator.data_loader is not None, "Missing source traffic fields or trajectory")
    maxima = {}
    for key in keys:
        name = STATS_KEYS.get(key, key)
        stats = validator.feature_stats.get(name)
        need(isinstance(stats, dict), f"Missing source statistics for {name}")
        value = stats.get("max")
        finite(value, f"Source maximum for {name}", nonnegative=key != "pressure")
        maxima[key] = float(value)

    buckets = []
    template = None
    template_phase = None
    best = -1
    for node in sorted(validator.data_loader.intersection_ids):
        eligible = []
        for states, *_ in validator.data_loader.get_action_consistency_data(node, max_timesteps=None):
            # Native actions share a single green/red observation across physical phases.
            for phase, state in states.items():
                rows = _measurements(state, binary)
                if not rows:
                    continue
                need(all(set(row) == set(keys) for row in rows), "Inconsistent traffic field coverage")
                positive = sum(x > TOLERANCE for row in rows for x in row.values())
                if positive:
                    eligible.append((phase, states if binary else state))
                if positive > best:
                    best = positive
                    template_phase = phase
                    template = states if binary else state
                if binary:
                    break
        if eligible:
            # Spread the bounded comparisons over time, even after long empty prefixes.
            n = min(25, len(eligible))
            buckets.append([eligible[(2 * i + 1) * len(eligible) // (2 * n)] for i in range(n)])

    need(buckets, "No positive demand for a zero-demand comparison in the source trajectory")
    pairs = [item for group in zip_longest(*buckets) for item in group if item is not None]
    if len(buckets) > 25:
        pairs = [pairs[i * (len(buckets) - 1) // 24] for i in range(25)]
    pairs = pairs[:25]

    if binary:
        current = next(iter(template.values()))["current_phase"]
        boundaries = []
        for name, state in _cases(template[current], maxima, True):
            bundle = deepcopy(template)
            for phase_state in bundle.values():
                phase_state["binary_features"] = dict(state["binary_features"])
            boundaries.append((name, bundle))
    else:
        boundaries = list(_cases(template, maxima, False))
    return template_phase, boundaries, pairs
