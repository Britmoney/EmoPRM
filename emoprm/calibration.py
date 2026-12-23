import math

import numpy as np


def fit_reference(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(x) < 10:
        raise ValueError(f"reference needs >= 10 values, got {len(x)}")
    med = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - med)))
    return dict(median=med, scale=scale, n=int(len(x)))


def robust_z(x, ref):
    if x is None or ref is None or ref["scale"] <= 0:
        return None
    return (x - ref["median"]) / ref["scale"]


def fit_isotonic(x, y):
    """Fit a nondecreasing curve, pooling tied measurements before PAVA."""
    if len(x) != len(y) or not len(x):
        raise ValueError("calibration requires paired measurements and ratings")
    if not np.isfinite(x).all() or not all(0 <= v <= 1 for v in y):
        raise ValueError("expected finite measurements and vote shares in [0, 1]")
    grouped = {}
    for a, b in zip(x, y):
        total, count = grouped.get(a, (0.0, 0))
        grouped[a] = (total + b, count + 1)
    xs = sorted(grouped)
    blocks = []
    for i, a in enumerate(xs):
        total, count = grouped[a]
        blocks.append([i, i, total, count])
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            right, left = blocks.pop(), blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    ys = [0.0] * len(xs)
    for start, end, total, count in blocks:
        ys[start:end + 1] = [total / count] * (end - start + 1)
    return xs, ys


def probability(score, knots):
    if score is None or not math.isfinite(score) or not knots['x']:
        return None
    return float(np.interp(score, knots['x'], knots['y']))


def continuous_target(statement, scores, direct):
    if statement.get('polarity') not in ('present', 'absent'):
        raise ValueError('unknown polarity')
    model = direct.get(f'{statement["cue"]}|{statement["value"]}')
    if not model:
        return None, 'no_continuous_calibration'
    value = probability(scores.get(model['score']), model)
    if value is None:
        return None, 'no_measurement'
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('invalid isotonic probability')
    if statement['polarity'] == 'absent':
        value = 1 - value
    return float(value), 'calibrated'
