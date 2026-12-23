import unittest

from emoprm.calibration import fit_isotonic, fit_reference, probability, robust_z
from emoprm.claims import admission
from emoprm.critic import two_way
from emoprm.metrics import within_auroc


class CoreTest(unittest.TestCase):
    def test_tied_measurements_keep_their_counts(self):
        x, y = fit_isotonic([1, 1, 2, 3], [0, 1, 0, 1])
        self.assertEqual(x, [1, 2, 3])
        self.assertEqual(y, [1/3, 1/3, 1])
        self.assertAlmostEqual(probability(2.5, dict(x=x, y=y)), 2/3)
        self.assertIsNone(probability(float('inf'), dict(x=x, y=y)))

    def test_reference(self):
        self.assertIsNone(robust_z(3, fit_reference([3] * 10)))
        self.assertEqual(robust_z(5, fit_reference(range(11))), 0)

    def test_source_scope_and_modality(self):
        s = dict(span='furrowing', cue='v_frown', value='yes', time_scope='whole', polarity='present')
        self.assertIsNone(admission(s, 'visual', 'brow furrowing'))
        self.assertEqual(admission(s, 'visual', 'brow lifted'), 'grounding_or_original_anchor_failure')
        self.assertEqual(admission(s, 'acoustic', 'furrowing'), 'modality_mismatch')
        self.assertEqual(admission(dict(s, time_scope='end'), 'visual', 'furrowing'),
                         'unsupported_temporal_scope')

    def test_stratum_pair_weight_and_ties(self):
        def unit(value, label, score):
            return dict(cue='a_volume', value=value, polarity='present', y=label, pred={'m': score})

        units = [unit('loud', 1, .4), unit('loud', 0, .4), unit('loud', 0, .3),
                 unit('soft', 1, .8), unit('soft', 0, .9)]
        self.assertEqual(within_auroc(units, 'm'), .5)
        self.assertIsNone(within_auroc(units[:1], 'm'))

    def test_readout_ignores_other_tokens(self):
        self.assertAlmostEqual(two_way([1000, 1000, 2000], 0, 1), .5)
