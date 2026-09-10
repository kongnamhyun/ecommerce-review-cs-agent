"""Small synthetic contract tests; do not open real Test data or train models."""
import unittest
import pandas as pd
from src.models.transformer.common import Encoded, LABELS, L2I, I2L, encode, metrics


class Contracts(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(L2I, {'negative': 0, 'neutral': 1, 'positive': 2})
        self.assertEqual([I2L[L2I[x]] for x in LABELS], LABELS)

    def test_aspect_pair_excludes_context(self):
        calls = []
        def tokenizer(*args, **kwargs):
            calls.append((args, kwargs))
        frame = pd.DataFrame({'aspect': ['size'], 'aspect_text': ['good'],
                              'review_text': ['not an allowed aspect input']})
        encode(tokenizer, frame, 'aspect', max_length=128)
        self.assertEqual(calls, [((['size'],), {'text_pair': ['good'], 'max_length': 128})])

    def test_metrics_fixed_classes(self):
        self.assertEqual(metrics(LABELS, LABELS)['macro_f1'], 1.0)
        self.assertAlmostEqual(metrics(['positive'], ['positive'])['macro_f1'], 1 / 3)

    def test_encoded_labels(self):
        ds = Encoded({'input_ids': [[1, 2]], 'attention_mask': [[1, 1]]}, [2])
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]['labels'], 2)


if __name__ == '__main__':
    unittest.main()
