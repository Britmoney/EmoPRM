"""Synthetic training rows and rating logits. No media files are read."""
import torch

from emoprm.calibration import continuous_target, fit_isotonic
from emoprm.claims import admission, group_weights, messages
from emoprm.critic import rating_loss, two_way
from emoprm.metrics import within_auroc
from emoprm.swap import augment


def main():
    x, y = fit_isotonic([-2, -1, 0, 1, 2], [0, 0.5, 0, 0.5, 1])
    models = {'a_volume|loud': dict(score='eff.alpha_z', x=x, y=y)}
    scores = {'a': {'eff.alpha_z': -1}, 'b': {'eff.alpha_z': 2},
              'c': {'eff.alpha_z': 1}, 'd': {'eff.alpha_z': 1.5}}
    claim = dict(span='not loud', cue='a_volume', value='loud', polarity='absent', time_scope='whole')
    prefix = 'The speaker is not loud.'
    reason = admission(claim, 'acoustic', source=prefix)
    if reason:
        raise ValueError(reason)

    instances = {str(i): dict(id=clip, statement=claim, prefix=prefix)
                 for i, clip in enumerate(['a', 'a', 'b', 'c', 'd'])}
    weights, groups = group_weights(list(instances.values()))
    rows = []
    for (key, instance), weight in zip(instances.items(), weights):
        clip = instance['id']
        target, _ = continuous_target(claim, scores[clip], models)
        rows.append(dict(key=key, group=f'{clip}|a_volume|loud|absent', target=target,
                         messages=messages(instance, {}, '+'), weight=weight,
                         videos=[f'video/{clip}.mp4'], audios=[f'audio/{clip}.wav']))
    swapped = augment(rows, instances, scores, models)
    print(f'Dfull: {len(rows)} rows in {groups} groups; Dswap: {len(swapped)} rows')
    print(f'P(loud) = {y[1]:.2f}, target for "not loud" = {rows[0]["target"]:.2f}')

    logits = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 0.]], requires_grad=True)
    loss = rating_loss(logits, 0, 1, [r['target'] for r in rows[1:]], [r['weight'] for r in rows[1:]])
    loss.backward()
    units = [dict(claim, y=label, pred={'critic': two_way(row, 0, 1)})
             for row, label in zip(logits.detach(), [1, 0, 0, 1])]
    print(f'Synthetic batch loss: {loss.item():.4f}')
    print(f'Synthetic within-stratum AUROC: {within_auroc(units, "critic"):.3f}')


if __name__ == '__main__':
    main()
