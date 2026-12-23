import math
import re
from collections import defaultdict

LEXICON = {
    ('a_volume', 'loud'): (
        'loud', 'louder', 'shout', 'shouting', 'yell',
        'yelling', 'raised volume', 'high volume', 'strong volume', 'booming',
        'project', 'raised voice', 'raises voice', 'voice raised',
    ),
    ('a_volume', 'soft'): (
        'soft', 'softer', 'quiet', 'quieter', 'hushed',
        'whisper', 'whispering', 'low volume', 'subdued', 'muted',
        'gentle volume',
    ),
    ('v_frown', 'yes'): (
        'frown', 'furrow', 'brow lower', 'lowered brow', 'drawn together',
        'creased brow', 'scowl', 'tense brow', 'tensed brow', 'tense eyebrow',
        'tensed eyebrow', 'brows down', 'eyebrows down', 'knitted brow', 'pinched brow',
    ),
}


# "Loudness" names a dimension, not the value "loud".
_SUFFIX = r"(?:s|es|d|ed|ing|ly|ily|er|est)?"
FILLER = r"(?:\s+(?:is|are|was|were|be|being|been|slightly|slight|very|quite|somewhat|a|an|the|his|her|their|" \
         r"really|rather|extremely|so|too|visibly|noticeably))*"

LABEL_SET = "[angry, happy, neutral, sad, surprise, worried]"
INSTRUCTION = ('Rate the highlighted perceptual evidence claim in this emotion-recognition reply. '
               'Respond with exactly + for a positive rating or - for a negative rating. '
               'The reply prefix is context; rate only the highlighted claim, not every statement in the prefix.')


def _norm(text):
    return re.sub(r"\s+", " ", text.lower().replace("\u2019", "'"))


def _form_pattern(form):
    words = form.split()
    body = (FILLER + r"\s+").join(re.escape(w) for w in words)
    return r"(?<![a-z])" + body + _SUFFIX + r"(?![a-z])"


def _modality(cue):
    return "visual" if cue.startswith("v_") else "acoustic" if cue.startswith("a_") else None


def admission(statement, modality, source=None):
    """Return the rejection reason, or None for a scorable claim."""
    cue, value = statement.get('cue'), statement.get('value')
    if (cue, value) not in LEXICON:
        return 'outside_frozen_target_registry'
    span = statement.get('span') or ''
    if source is None:
        grounded = statement.get('anchor') == 'anchored'
    else:
        grounded = bool(span) and span in source
    if statement.get('grounding_error') or not grounded:
        return 'grounding_or_original_anchor_failure'
    if not any(re.search(_form_pattern(form), _norm(span)) for form in LEXICON[cue, value]):
        return 'current_verbatim_anchor_failure'
    if statement.get('time_scope') != 'whole':
        return 'unsupported_temporal_scope'
    if statement.get('modality', modality) != modality or _modality(cue) != modality:
        return 'modality_mismatch'
    if statement.get('polarity') not in ('present', 'absent'):
        return 'unknown_polarity'
    return None


def messages(instance, clip, label):
    zh = clip.get('subtitle_zh') or '(not available)'
    en = clip.get('subtitle_en') or '(not available)'
    s = instance['statement']
    query = (f'<video><audio>{INSTRUCTION}\nSubtitle (original): {zh}\nSubtitle (English): {en}\n'
             f'Emotion labels: {LABEL_SET}\nReply prefix:\n{instance["prefix"]}\n\n'
             f'Highlighted claim (verbatim): {s["span"]}\n'
             f'Target: {s["cue"]} = {s["value"]}; polarity = {s["polarity"]}; scope = whole clip.\n'
             'Rating:')
    return [dict(role='user', content=query), dict(role='assistant', content=label)]


def group_weights(rows):
    """Share total weight N/G among repetitions of a claim in one clip."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        s = row['statement']
        groups[(row['id'], s['cue'], s['value'], s['polarity'])].append(i)
    weights = [0.0] * len(rows)
    for indices in groups.values():
        for i in indices:
            weights[i] = len(rows) / len(groups) / len(indices)
    return weights, len(groups)


def cell_rows(instances, scope, shape):
    if scope not in ('all', 'high') or shape not in ('hard', 'soft'):
        raise ValueError('expected all/high and hard/soft')
    selected = [r for r in instances if r[f'scope_{scope}']]
    weights, groups = group_weights(selected)
    rows = []
    for r, weight in zip(selected, weights):
        target = r[f'hard_{scope}'] if shape == 'hard' else r['soft_target']
        if target is None or not math.isfinite(target):
            raise ValueError(f'{r["key"]}: invalid {shape} target')
        rows.append(dict(instance=r, target=float(target), weight=float(weight)))
    return rows, groups
