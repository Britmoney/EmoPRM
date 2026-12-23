import functools
import math
import random


def two_way(logits_row, plus_id, minus_id):
    """Normalize the two rating logits at the position preceding the label."""
    a, b = float(logits_row[plus_id]), float(logits_row[minus_id])
    m = max(a, b)
    ea, eb = math.exp(a - m), math.exp(b - m)
    return ea / (ea + eb)


def rating_loss(logits, plus_id, minus_id, target, weight):
    """Weighted binary cross-entropy on the positive-minus-negative logit."""
    import torch
    import torch.nn.functional as F

    margin = logits[..., plus_id] - logits[..., minus_id]
    target = torch.as_tensor(target, device=margin.device, dtype=margin.dtype).reshape_as(margin)
    weight = torch.as_tensor(weight, device=margin.device, dtype=margin.dtype)
    if weight.ndim:
        weight = weight.reshape_as(margin)
    return (F.binary_cross_entropy_with_logits(margin, target, reduction='none') * weight).mean()


def patch_forward(cls):
    """Project only the hidden state that predicts the rating token (batch size 1)."""
    import torch
    original = cls.forward
    if getattr(original, '_grouped_rating_bce', False):
        return

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        target = kwargs.pop('soft_target', None)
        weight = kwargs.pop('sample_weight', None)
        plus = kwargs.pop('positive_token_id', None)
        minus = kwargs.pop('negative_token_id', None)
        labels = kwargs.get('labels')
        if target is None:
            if any(v is not None for v in (weight, plus, minus)):
                raise ValueError('incomplete grouped rating inputs')
            return original(self, *args, **kwargs)
        if labels is None or labels.ndim != 2 or labels.shape[0] != 1:
            raise ValueError('grouped rating BCE requires labels and per-device batch size 1')
        if plus is None or minus is None or weight is None:
            raise ValueError('rating token ids and sample weight are required')
        rating = torch.nonzero(labels[0] == plus, as_tuple=False).flatten()
        if len(rating) != 1 or int(rating[0]) < 1:
            raise ValueError('expected exactly one shifted + rating label')
        prediction_position = rating - 1
        old_head, old_loss = self.lm_head.forward, self.loss_function

        def project(hidden):
            if hidden.shape[:2] != labels.shape:
                raise ValueError('hidden/label sequence shape drift')
            return old_head(hidden.index_select(1, prediction_position))

        def loss(logits, **loss_kwargs):
            if logits.shape[:2] != (1, 1):
                raise ValueError('rating projection shape drift')
            return rating_loss(logits[0, 0], plus, minus, target, weight)

        self.lm_head.forward, self.loss_function = project, loss
        try:
            return original(self, *args, **kwargs)
        finally:
            self.lm_head.forward, self.loss_function = old_head, old_loss

    forward._grouped_rating_bce = True
    cls.forward = forward


def shuffled_indices(indices, updates, accumulation, seed):
    if not len(indices) and updates * accumulation > 0:
        raise ValueError("cannot sample from empty indices")
    order, epoch = [], 0
    while len(order) < updates * accumulation:
        current = list(indices)
        random.Random(seed + epoch).shuffle(current)
        order.extend(current)
        epoch += 1
    return order[:updates * accumulation]
