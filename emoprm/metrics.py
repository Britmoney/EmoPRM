from collections import defaultdict


def stratum(u):
    return u['cue'], u['value'], u['polarity']


def within_auroc(units, method):
    """Pool positive-negative pairs only within cue, value and polarity."""
    groups = defaultdict(list)
    for u in units:
        p = u['pred'].get(method)
        if u['y'] is None or p is None:
            continue
        groups[stratum(u)].append((p, u['y']))
    num = den = 0.0
    for rows in groups.values():
        pos = [p for p, y in rows if y == 1]
        neg = [p for p, y in rows if y == 0]
        n = len(pos) * len(neg)
        if n:
            num += sum((a > b) + .5 * (a == b) for a in pos for b in neg)
            den += n
    return num / den if den else None
