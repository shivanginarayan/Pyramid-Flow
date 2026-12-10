"""Pure schedule selection; calibration uses timing only, never quality."""
import itertools
import math


def choose(costs, emphasis):
    if len(costs) != 3 or any(c <= 0 or not math.isfinite(c) for c in costs):
        raise ValueError('Expected three positive finite stage costs')
    budget = sum(costs) * 10
    desired = [v * budget / sum(c * e for c, e in zip(costs, emphasis))
               for v in emphasis]
    candidates = []
    for steps in itertools.product(range(2, 41), repeat=3):
        ratio = sum(c * s for c, s in zip(costs, steps)) / budget
        if abs(ratio - 1) <= .02 and steps != (10, 10, 10):
            loss = sum(math.log(s / d) ** 2 for s, d in zip(steps, desired))
            candidates.append((loss, steps))
    if not candidates:
        raise RuntimeError('No budget-matched schedule')
    return list(min(candidates)[1])
