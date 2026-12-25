import unittest
from unittest.mock import Mock

from api_endpoints import APIEndpoints, PredictionRequest


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.security = Mock()
        self.security.validate_and_sanitize_input.return_value = (True, "Text")
        self.analytics = Mock()
        self.api = APIEndpoints(Mock(), self.security, self.analytics)

    def test_absent_models_return_unavailable_without_inventing_scores(self):
        result = self.api.predict_text(PredictionRequest("Text"), "guest")
        self.assertEqual(result["code"], 503)
        self.assertNotIn("prediction", result)
        self.assertFalse(self.api.batch_predict(["Text"], "CNN", "guest")["success"])
        self.analytics.track_prediction.assert_not_called()
        self.api.model_loader.load_model.assert_not_called()

    def test_api_uses_supplied_model_each_time(self):
        svm = Mock()
        svm.classes_ = [0, 1]
        svm.predict.return_value = [1]
        svm.predict_proba.return_value = [[0.15, 0.85]]
        self.api.models = {"svm": svm, "vectorizer": Mock()}
        for _ in range(2):
            result = self.api.predict_text(PredictionRequest("Text", "SVM"), "guest")
            self.assertTrue(result["success"])
            self.assertEqual(result["data"]["prediction"], "AI")
            self.assertEqual(result["data"]["confidence"], 0.85)
        self.assertEqual(svm.predict.call_count, 2)
