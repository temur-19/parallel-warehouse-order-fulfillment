import asyncio
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import app.ml.predict as prediction
import app.ml.train as training
from app.ml.features import (
    ENGINEERED_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    add_engineered_features,
)


class TrainingPipelineTests(unittest.TestCase):
    def test_feature_transform_handles_zero_balances_and_empty_type(self):
        raw = pd.DataFrame(
            {
                "step": [1],
                "amount": [0.0],
                "oldbalanceOrg": [0.0],
                "oldbalanceDest": [0.0],
                "isFlaggedFraud": [0],
                "type": [""],
            }
        )

        transformed = add_engineered_features(raw)

        self.assertEqual(list(raw.columns), list(RAW_FEATURE_COLUMNS))
        self.assertTrue(
            set(ENGINEERED_FEATURE_COLUMNS).issubset(transformed.columns)
        )
        self.assertTrue(
            np.isfinite(
                transformed.loc[:, ENGINEERED_FEATURE_COLUMNS]
                .to_numpy(dtype=np.float64)
            ).all()
        )
        self.assertEqual(transformed["amount_to_balance"].iloc[0], 0.0)

    def test_split_rejects_too_few_examples_for_stratification(self):
        data = pd.DataFrame(
            {
                "step": np.arange(14, dtype=np.int16),
                "amount": np.ones(14, dtype=np.float32),
                "oldbalanceOrg": np.ones(14, dtype=np.float32),
                "oldbalanceDest": np.ones(14, dtype=np.float32),
                "isFlaggedFraud": np.zeros(14, dtype=np.int8),
                "type": ["TRANSFER"] * 14,
                "isFraud": np.array([0] * 7 + [1] * 7, dtype=np.int8),
            }
        )

        with self.assertRaisesRegex(ValueError, "kamida 8"):
            training.split_training_data(data)

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow"),
        "Install requirements.txt to run the Parquet cache test.",
    )
    def test_filtered_cache_is_reused_for_an_unchanged_csv(self):
        data = pd.DataFrame(
            {
                "step": np.arange(8, dtype=np.int16) + 1,
                "type": [
                    "TRANSFER",
                    "CASH_OUT",
                    "PAYMENT",
                    "TRANSFER",
                    "CASH_OUT",
                    "PAYMENT",
                    "TRANSFER",
                    "CASH_OUT",
                ],
                "amount": np.full(8, 1_000, dtype=np.float32),
                "oldbalanceOrg": np.full(8, 10_000, dtype=np.float32),
                "oldbalanceDest": np.zeros(8, dtype=np.float32),
                "isFlaggedFraud": np.zeros(8, dtype=np.int8),
                "isFraud": np.array([0, 1, 1, 0, 1, 0, 1, 0], dtype=np.int8),
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "cache-test.csv"
            data.to_csv(csv_path, index=False)
            first_load = training.load_training_data(csv_path)
            cache_path = training._cache_path_for(csv_path)

            self.assertTrue(cache_path.is_file())
            self.assertTrue(set(first_load["type"].astype(str)).issubset(
                {"TRANSFER", "CASH_OUT"}
            ))
            with patch.object(
                training.pd,
                "read_csv",
                side_effect=AssertionError("Cache should avoid rereading CSV"),
            ):
                cached_load = training.load_training_data(csv_path)

        pd.testing.assert_frame_equal(first_load, cached_load)

    def test_csv_cli_train_save_reload_and_predict(self):
        row_count = 600
        indices = np.arange(row_count)
        fraud = (indices % 10 == 0).astype(np.int8)
        amounts = np.where(
            fraud == 1,
            250_000 + indices * 100,
            1_000 + (indices % 40) * 500,
        ).astype(np.float32)
        rows = pd.DataFrame(
            {
                "step": (indices % 744 + 1).astype(np.int16),
                "type": np.where(indices % 2, "TRANSFER", "CASH_OUT"),
                "amount": amounts,
                "oldbalanceOrg": np.where(
                    fraud == 1, amounts, amounts * 2 + 5_000
                ).astype(np.float32),
                "oldbalanceDest": (indices % 20 * 1_000).astype(np.float32),
                "isFlaggedFraud": np.zeros(row_count, dtype=np.int8),
                "isFraud": fraud,
            }
        )
        non_transaction_rows = pd.DataFrame(
            {
                "step": np.arange(60, dtype=np.int16) + 1,
                "type": ["PAYMENT"] * 60,
                "amount": np.full(60, 2_000, dtype=np.float32),
                "oldbalanceOrg": np.full(60, 10_000, dtype=np.float32),
                "oldbalanceDest": np.zeros(60, dtype=np.float32),
                "isFlaggedFraud": np.zeros(60, dtype=np.int8),
                "isFraud": np.ones(60, dtype=np.int8),
            }
        )
        data = pd.concat(
            (rows, non_transaction_rows),
            ignore_index=True,
        )

        previous_threshold = prediction.FRAUD_THRESHOLD
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            csv_path = directory / "synthetic.csv"
            model_path = directory / "model.pkl"
            metadata_path = directory / "model_meta.json"
            benchmark_path = directory / "train_scaling.csv"
            data.to_csv(csv_path, index=False)

            try:
                read_csv = pd.read_csv

                def read_csv_with_available_engine(*args, **kwargs):
                    if (
                        importlib.util.find_spec("pyarrow") is None
                        and kwargs.get("engine") == "pyarrow"
                    ):
                        kwargs["engine"] = "c"
                    return read_csv(*args, **kwargs)

                with (
                    patch.object(training, "MODEL_PATH", model_path),
                    patch.object(training, "MODEL_META_PATH", metadata_path),
                    patch.object(training, "BENCHMARK_PATH", benchmark_path),
                    patch.object(
                        training.pd,
                        "read_csv",
                        side_effect=read_csv_with_available_engine,
                    ),
                ):
                    training.main(
                        [
                            "--data",
                            str(csv_path),
                            "--workers",
                            "8",
                            "--neg-ratio",
                            "3",
                            "--no-cache",
                        ]
                    )
                    saved_model = model_path.read_bytes()
                    saved_metadata = metadata_path.read_bytes()
                    training.main(
                        [
                            "--data",
                            str(csv_path),
                            "--workers",
                            "1",
                            "--neg-ratio",
                            "3",
                            "--no-cache",
                            "--benchmark",
                        ]
                    )
                    self.assertEqual(model_path.read_bytes(), saved_model)
                    self.assertEqual(
                        metadata_path.read_bytes(), saved_metadata
                    )
                    self.assertTrue(benchmark_path.is_file())

                models = joblib.load(model_path)
                self.assertIsInstance(models, list)
                self.assertGreaterEqual(len(models), 1)
                self.assertEqual(
                    list(models[0].feature_names_in_),
                    list(RAW_FEATURE_COLUMNS),
                )
                self.assertEqual(list(models[0].classes_), [0, 1])

                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import asyncio, joblib, sys; "
                            "from pathlib import Path; "
                            "import app.ml.predict as prediction; "
                            "models = joblib.load(sys.argv[1]); "
                            "assert list(models[0].feature_names_in_) == "
                            "['step', 'amount', 'oldbalanceOrg', "
                            "'oldbalanceDest', 'isFlaggedFraud', 'type']; "
                            "prediction.MODEL_PATH = Path(sys.argv[1]); "
                            "prediction.MODEL_META_PATH = Path(sys.argv[2]); "
                            "prediction.FRAUD_THRESHOLD = "
                            "prediction._load_threshold(); "
                            "result = asyncio.run(prediction.predict_transaction("
                            "{'step': 10, 'type': 'TRANSFER', 'amount': 5000, "
                            "'oldbalanceOrg': 200000, 'oldbalanceDest': 300000, "
                            "'isFlaggedFraud': 0})); "
                            "assert 0 <= result['model_risk_score'] <= 1"
                        ),
                        str(model_path),
                        str(metadata_path),
                    ],
                    cwd=training.PROJECT_ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                with (
                    patch.object(prediction, "MODEL_PATH", model_path),
                    patch.object(
                        prediction,
                        "MODEL_META_PATH",
                        metadata_path,
                    ),
                ):
                    prediction._load_model.cache_clear()
                    prediction.FRAUD_THRESHOLD = prediction._load_threshold()
                    threshold = prediction.FRAUD_THRESHOLD
                    result = asyncio.run(
                        prediction.predict_transaction(
                            {
                                "step": 10,
                                "type": "TRANSFER",
                                "amount": 5_000,
                                "oldbalanceOrg": 0,
                                "oldbalanceDest": 0,
                                "isFlaggedFraud": 0,
                            }
                        )
                    )
                self.assertTrue(0.0 <= threshold <= 1.0)
                self.assertTrue(np.isfinite(result["model_risk_score"]))
                self.assertEqual(result["fraud_threshold"], threshold)
                self.assertTrue(metadata_path.is_file())
            finally:
                prediction._load_model.cache_clear()
                prediction.FRAUD_THRESHOLD = previous_threshold


if __name__ == "__main__":
    unittest.main()
