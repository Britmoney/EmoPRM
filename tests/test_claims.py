import unittest

from emoprm import claims
from emoprm.calibration import continuous_target


def stmt(span='frowning', cue='v_frown', value='yes', polarity='present'):
    return dict(span=span, cue=cue, value=value, polarity=polarity, time_scope='whole',
                modality='visual' if cue.startswith('v_') else 'acoustic', anchor='anchored',
                grounding_error=None)


class ClaimAblationTest(unittest.TestCase):
    def test_negated_loud_is_not_soft_and_normal_is_not_a_target(self):
        negated = stmt('not loud', 'a_volume', 'loud', 'absent')
        self.assertIsNone(claims.admission(negated, 'acoustic'))
        soft = stmt('not loud', 'a_volume', 'soft')
        self.assertEqual(claims.admission(soft, 'acoustic'), 'current_verbatim_anchor_failure')
        normal = stmt('normal volume', 'a_volume', 'normal')
        self.assertEqual(claims.admission(normal, 'acoustic'), 'outside_frozen_target_registry')

    def test_unknown_is_not_half_and_absence_is_logical_complement(self):
        direct = {'v_frown|yes': dict(score='lf.au04', x=[0, 1], y=[0, 1])}
        p, why = continuous_target(stmt(), {'lf.au04': .25}, direct)
        self.assertEqual((p, why), (.25, 'calibrated'))
        p, _ = continuous_target(stmt(polarity='absent'), {'lf.au04': .25}, direct)
        self.assertEqual(p, .75)
        p, why = continuous_target(stmt(), {'lf.au04': None}, direct)
        self.assertIsNone(p)
        self.assertEqual(why, 'no_measurement')

    def test_group_weights_give_each_independent_group_equal_total(self):
        rows = [dict(id='a', statement=stmt()), dict(id='a', statement=stmt()),
                dict(id='b', statement=stmt())]
        weights, groups = claims.group_weights(rows)
        self.assertEqual(groups, 2)
        self.assertAlmostEqual(sum(weights[:2]), sum(weights[2:]))
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0)

    def test_hard_soft_pairs_have_identical_rows_and_weights(self):
        base = dict(key='x', chain_key='a|0|0', id='a', statement=stmt(), soft_target=.5,
                    scope_high=True, scope_all=True,
                    hard_high=0, hard_all=1)
        high_hard, _ = claims.cell_rows([base], 'high', 'hard')
        high_soft, _ = claims.cell_rows([base], 'high', 'soft')
        self.assertEqual(high_hard[0]['target'], 0.0)
        self.assertEqual(high_soft[0]['target'], .5)
        self.assertEqual(high_hard[0]['weight'], high_soft[0]['weight'])
        all_hard, _ = claims.cell_rows([base], 'all', 'hard')
        all_soft, _ = claims.cell_rows([base], 'all', 'soft')
        self.assertEqual(all_hard[0]['target'], 1.0)
        self.assertEqual(all_soft[0]['target'], .5)

    def test_scope_masks_do_not_admit_unknown(self):
        row = dict(statement=stmt(), scope_high=False, scope_all=False,
                   hard_high=None, hard_all=None, soft_target=None)
        self.assertEqual(claims.cell_rows([row], 'all', 'soft')[0], [])


if __name__ == '__main__':
    unittest.main()
