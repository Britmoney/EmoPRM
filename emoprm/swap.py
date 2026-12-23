import hashlib
import random

from .calibration import continuous_target


def media_paths(row, clip, donor):
    def swap(path):
        return path.replace(f'/{clip}.', f'/{donor}.')

    out = dict(videos=[swap(p) for p in row['videos']], audios=[swap(p) for p in row['audios']])
    if out['videos'] == row['videos'] or out['audios'] == row['audios']:
        raise ValueError(f'{row["key"]}: media path does not contain clip id {clip}')
    return out


def augment(rows, instances, scores, models, seed=20261113):
    """Keep each query fixed and relabel the donor media with the same teacher."""
    clips = sorted({instances[r['key']]['id'] for r in rows})
    pools = {}
    for r in rows:
        s = instances[r['key']]['statement']
        k = (s['cue'], s['value'], s['polarity'])
        if k in pools:
            continue
        values = [(c, continuous_target(s, scores[c], models)[0]) for c in clips if c in scores]
        values = [(c, v) for c, v in values if v is not None]
        pools[k] = dict(pos=[c for c, v in values if v >= .5], neg=[c for c, v in values if v < .5], value=dict(values))
    out_rows = []
    for r in rows:
        inst = instances[r['key']]
        s, clip = inst['statement'], inst['id']
        k = (s['cue'], s['value'], s['polarity'])
        pool = pools[k]
        rng = random.Random(int(hashlib.sha256(f'{seed}|{r["key"]}'.encode()).hexdigest(), 16))
        want_pos = rng.random() < .5
        side = (pool['pos'] or pool['neg']) if want_pos else (pool['neg'] or pool['pos'])
        # A side containing only the source clip yields no donor.
        candidates = [c for c in side if c != clip]
        out_rows.append(r)
        if not candidates:
            continue
        donor = rng.choice(candidates)
        target = pool['value'][donor]
        out_rows.append(dict(r, key=f'{r["key"]}|swap:{donor}', target=float(target),
                             group=f'{r["group"]}|swap', **media_paths(r, clip, donor)))
    return out_rows
