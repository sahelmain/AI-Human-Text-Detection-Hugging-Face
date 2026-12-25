"""Offline tests with in-memory doubles. No downloads or deserialization."""

import unittest
from unittest.mock import Mock

import torch
from text_pipeline import build_vocabulary, encode, normalize, predict


class TextPipelineTests(unittest.TestCase):
    def test_case_punctuation_unknown_and_padding(self):
        vocabulary = build_vocabulary(["Re-use! alpha", "reuse ALPHA", "rare"])
        self.assertEqual(normalize(" Re-use 42! "), "reuse")
        self.assertEqual(encode("RE-use? rare", vocabulary, 4), [2, 1, 0, 0])
        self.assertNotIn("rare", vocabulary)
        self.assertEqual(len(encode("alpha", vocabulary)), 200)

    def test_neural_model_receives_saved_length_and_training_ids(self):
        vocabulary = build_vocabulary(["a a b b"])
        network = Mock(return_value=torch.tensor([[0.0, 2.0]]))
        models = {"cnn": network, "vocab_to_idx": vocabulary,
                  "model_configs": {"max_seq_length": 3}}
        text = "a! B unknown a"
        label, scores, score = predict(text, "CNN", models)
        self.assertEqual(network.call_args.args[0].tolist(), [encode(text, vocabulary, 3)])
        self.assertEqual(label, 1)
        self.assertAlmostEqual(score, scores[1])
        self.assertAlmostEqual(sum(scores), 1, places=6)

    def test_svm_score_follows_returned_class_even_if_probability_order_differs(self):
        vectorizer, model = Mock(), Mock()
        model.classes_ = [1, 0]
        model.predict.return_value = [0]
        model.predict_proba.return_value = [[0.56, 0.44]]
        result = predict("An ESSAY.", "svm", {"svm": model, "vectorizer": vectorizer})
        vectorizer.transform.assert_called_once_with(["an essay"])
        self.assertEqual(result, (0, [0.44, 0.56], 0.44))

    def test_unknown_model_and_empty_input_fail(self):
        for text, model in [("abc", "missing"), ("123!", "cnn")]:
            with self.assertRaises(ValueError):
                predict(text, model, {})
        with self.assertRaises(ValueError):
            encode("word", {}, 0)
