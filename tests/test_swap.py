import unittest

from emoprm.swap import augment


class MediaSwapTest(unittest.TestCase):
    def test_swap_keeps_text_changes_media_and_uses_donor_teacher(self):
        models = {'v_frown|yes': dict(score='lf.au04', x=[0.0, 1.0], y=[0.0, 1.0])}
        clips = [f'c{i}' for i in range(20)]
        scores = [dict(clip=c, scores={'lf.au04': i / 19}) for i, c in enumerate(clips)]
        rows, inst = [], []
        for i, c in enumerate(clips):
            pol = 'absent' if i % 5 == 0 else 'present'
            key = f'{c}|0|0|visual|0'
            st = dict(cue='v_frown', value='yes', polarity=pol)
            inst.append(dict(key=key, id=c, statement=st))
            rows.append(dict(key=key, messages=[dict(role='user', content=f'text {c}'), dict(role='assistant', content='+')],
                             target=.3, weight=1.0, group=f'{c}|v_frown|yes|{pol}',
                             videos=[f'video/{c}.mp4'], audios=[f'audio/{c}.wav']))
        out = augment(rows, {r['key']: r for r in inst}, {r['clip']: r['scores'] for r in scores}, models)
        self.assertEqual(len(out), 40)
        value = {c: i / 19 for i, c in enumerate(clips)}
        for orig, sw in zip(out[::2], out[1::2]):
            self.assertEqual(orig, rows[out[::2].index(orig)])
            self.assertEqual(sw['messages'], orig['messages'])
            donor = sw['key'].split('|swap:')[1]
            src = orig['key'].split('|')[0]
            self.assertNotEqual(donor, src)
            self.assertEqual(sw['videos'], [f'video/{donor}.mp4'])
            self.assertEqual(sw['audios'], [f'audio/{donor}.wav'])
            pol = orig['group'].split('|')[-1]
            expect = 1 - value[donor] if pol == 'absent' else value[donor]
            self.assertAlmostEqual(sw['target'], expect)


if __name__ == '__main__':
    unittest.main()
