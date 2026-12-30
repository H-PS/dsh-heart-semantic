"""Synthetic-only checks for the S84 offline semantic encoder."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT66 = HERE.parents[1] / "HEART-R7-V66-Local"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT66 / "v75"))

import encoder
from spans.pool75 import propose


class EncoderGeometryTests(unittest.TestCase):
    def test_projection_fixed_and_shaped(self):
        a = encoder.projection_matrix()
        b = encoder.projection_matrix()
        self.assertEqual(a.shape, (768, 256))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, encoder.projection_matrix(seed=8402)))

    def test_offset_mean_and_special_tokens(self):
        offsets = [[0, 0], [0, 2], [1, 2], [0, 0]]
        hidden = np.zeros((4, 6), dtype=np.float32)
        hidden[1] = 2.0
        hidden[2] = 6.0
        aligned = encoder.align_offsets(offsets, hidden, 2)
        self.assertEqual(aligned.shape, (2, 6))
        np.testing.assert_allclose(aligned[0], np.full(6, 2.0))
        np.testing.assert_allclose(aligned[1], np.full(6, 4.0))

    def test_missing_character_is_zero_and_whitespace_masked(self):
        offsets = [[0, 0], [0, 1], [2, 3], [0, 0]]
        hidden = np.arange(4 * 768, dtype=np.float32).reshape(4, 768) / 100.0
        projection = encoder.projection_matrix()
        features = encoder.character_features("甲 乙", offsets, hidden, projection)
        self.assertEqual(features.shape, (3, 256))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.all(features[1] == 0.0))
        self.assertAlmostEqual(float(features[0].std()), 1.0, places=5)

    def test_codepoint_features_convert_to_utf16_pool_spans(self):
        text = "😀好呀"
        self.assertEqual(len(text), 3)
        self.assertEqual(len(text.encode("utf-16-le")) // 2, 4)
        scores = np.zeros((3, 9), dtype=np.float32)
        scores[0, 0:3] = [0.99, 0.99, 0.99]
        scores[1, 3:6] = [0.99, 0.99, 0.99]
        scores[2, 6:9] = [0.99, 0.99, 0.99]
        frames = propose(text, scores, budget=4)
        self.assertTrue(frames)
        self.assertEqual(frames[0], ((0, 2), (2, 3), (3, 4)))

    @unittest.skipUnless(os.environ.get("HEART_S84_MODEL_TEST") == "1",
                         "set HEART_S84_MODEL_TEST=1 for local checkpoint probe")
    def test_local_safetensors_offline_synthetic_probe(self):
        encoder.configure_offline()
        model, tokenizer = encoder.load_local_encoder()
        texts = ["甲乙😀丙", "甲 乙"]
        feats, meta = encoder.encode_texts(
            texts, model, tokenizer, encoder.projection_matrix(), batch_size=2
        )
        self.assertEqual([x.shape for x in feats], [(4, 256), (3, 256)])
        self.assertTrue(all(np.isfinite(x).all() for x in feats))
        self.assertTrue(np.all(feats[1][1] == 0.0))
        self.assertEqual(meta["texts"], 2)
        encoded = tokenizer(["甲乙😀丙"], return_offsets_mapping=True,
                            truncation=False, add_special_tokens=True)
        offsets = encoded["offset_mapping"][0]
        self.assertTrue(all(0 <= a <= b <= 4 for a, b in offsets))


if __name__ == "__main__":
    unittest.main()
