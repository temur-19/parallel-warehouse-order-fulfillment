import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

import app.ml.predict as prediction


class ModelArtifactTests(unittest.TestCase):
    def test_threshold_uses_metadata_or_default_when_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata_path = Path(directory) / "model_meta.json"
            with patch.object(
                prediction,
                "MODEL_META_PATH",
                metadata_path,
            ):
                self.assertEqual(prediction._load_threshold(), 0.50)
                metadata_path.write_text(
                    '{"fraud_threshold": 0.37}\n',
                    encoding="utf-8",
                )
                self.assertEqual(prediction._load_threshold(), 0.37)

    def test_cpu_ensemble_artifact_loads_without_training_module_classes(self):
        features = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0]})
        labels = [0, 0, 1, 1]
        models = []
        for strategy in ("prior", "most_frequent"):
            model = Pipeline(
                [("classifier", DummyClassifier(strategy=strategy))]
            )
            model.fit(features, labels)
            models.append(model)

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pkl"
            joblib.dump(models, model_path)
            prediction._load_model.cache_clear()
            try:
                with patch.object(prediction, "MODEL_PATH", model_path):
                    loaded_models, feature_names = prediction._load_model()
                    self.assertEqual(len(loaded_models), 2)
                    self.assertEqual(list(feature_names), ["amount"])
                    self.assertGreaterEqual(
                        prediction._model_probability(
                            loaded_models,
                            pd.DataFrame({"amount": [10.0]}),
                        ),
                        0.0,
                    )
            finally:
                prediction._load_model.cache_clear()


if __name__ == "__main__":
    unittest.main()
