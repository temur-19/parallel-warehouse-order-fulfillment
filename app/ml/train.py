from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.ml.features import (  # noqa: E402
    ENGINEERED_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    add_engineered_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "PS_20174392719_1491204439457_log.csv"
MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")
MODEL_META_PATH = Path(__file__).resolve().with_name("model_meta.json")
BENCHMARK_PATH = PROJECT_ROOT / "benchmark_results" / "train_scaling.csv"

TARGET_COLUMN = "isFraud"
ALLOWED_TYPES = ("TRANSFER", "CASH_OUT")
CSV_COLUMNS = (*RAW_FEATURE_COLUMNS, TARGET_COLUMN)
NUMERIC_FEATURE_COLUMNS = tuple(
    column for column in RAW_FEATURE_COLUMNS if column != "type"
) + ENGINEERED_FEATURE_COLUMNS

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
NEG_RATIO_DEFAULT = 20.0
MIN_SAMPLES_PER_CLASS = 8
MAX_ITERATIONS = 300
NO_CHANGE_ITERATIONS = 20
CACHE_VERSION = 1

CSV_DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "oldbalanceDest": "float32",
    "isFlaggedFraud": "int8",
    TARGET_COLUMN: "int8",
}

_WORKER_X: pd.DataFrame | None = None
_WORKER_Y: pd.Series | None = None
_WORKER_POSITIVE_INDICES: np.ndarray | None = None
_WORKER_NEGATIVE_INDICES: np.ndarray | None = None
_WORKER_THREAD_LIMITER: Any = None


def available_physical_cpus() -> int:
    physical_count = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    effective_count = joblib.cpu_count()
    return max(1, min(physical_count, effective_count))


def _cache_path_for(data_path: Path) -> Path:
    resolved_path = data_path.resolve()
    source_stat = resolved_path.stat()
    source_hash = hashlib.sha256(
        str(resolved_path).encode("utf-8")
    ).hexdigest()[:10]
    return resolved_path.with_name(
        f"cache_{resolved_path.stem}_{source_hash}_"
        f"{source_stat.st_mtime_ns}_{source_stat.st_size}_v{CACHE_VERSION}.parquet"
    )


def load_training_data(
    data_path: Path = DATASET_PATH,
    use_cache: bool = True,
) -> pd.DataFrame:
    data_path = Path(data_path).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset topilmadi: {data_path}")

    cache_path = _cache_path_for(data_path)
    if use_cache and cache_path.is_file():
        print(f"Filtrlangan keshdan yuklanmoqda: {cache_path}")
        return pd.read_parquet(cache_path, engine="pyarrow")

    print(f"CSV pyarrow bilan yuklanmoqda: {data_path}")
    data = pd.read_csv(
        data_path,
        usecols=list(CSV_COLUMNS),
        dtype=CSV_DTYPES,
        engine="pyarrow",
    )
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"'{TARGET_COLUMN}' ustunida bo‘sh qiymatlar mavjud.")

    data = data.loc[
        data["type"].isin(ALLOWED_TYPES),
        list(CSV_COLUMNS),
    ].reset_index(drop=True)
    if data.empty:
        raise ValueError(
            "TRANSFER yoki CASH_OUT tranzaksiyalari topilmadi."
        )
    if data.isna().to_numpy().any():
        raise ValueError("Model ustunlarida bo‘sh qiymatlar mavjud.")

    targets = set(data[TARGET_COLUMN].unique().tolist())
    if not targets.issubset({0, 1}) or targets != {0, 1}:
        raise ValueError(
            "Filtrlangan datasetda isFraud faqat 0 va 1 bo‘lishi, "
            "ikkala sinf ham qatnashishi kerak."
        )

    print("Filtrlangan target taqsimoti:")
    print(data[TARGET_COLUMN].value_counts().sort_index().to_string())

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_name(
            f"{cache_path.stem}.{os.getpid()}.tmp.parquet"
        )
        try:
            data.to_parquet(
                temporary_path,
                engine="pyarrow",
                compression="snappy",
                index=False,
            )
            os.replace(temporary_path, cache_path)
            print(f"Filtrlangan kesh saqlandi: {cache_path}")
        finally:
            temporary_path.unlink(missing_ok=True)

    return data


def split_training_data(
    data: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:
    X = data.loc[:, list(RAW_FEATURE_COLUMNS)]
    y = data[TARGET_COLUMN]
    if y.value_counts().min() < MIN_SAMPLES_PER_CLASS:
        raise ValueError(
            "Train/validation/test stratified split uchun har bir sinfda "
            f"kamida {MIN_SAMPLES_PER_CLASS} ta tranzaksiya kerak."
        )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    del X, y
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )
    del X_train_val, y_train_val
    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )


def create_model_template(random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(NUMERIC_FEATURE_COLUMNS)),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["type"],
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    add_engineered_features,
                    validate=False,
                ),
            ),
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=MAX_ITERATIONS,
                    early_stopping=True,
                    n_iter_no_change=NO_CHANGE_ITERATIONS,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _initialize_worker(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    thread_limit: int,
) -> None:
    global _WORKER_X
    global _WORKER_Y
    global _WORKER_POSITIVE_INDICES
    global _WORKER_NEGATIVE_INDICES
    global _WORKER_THREAD_LIMITER

    _WORKER_X = X_train
    _WORKER_Y = y_train
    target_values = y_train.to_numpy(copy=False)
    _WORKER_POSITIVE_INDICES = np.flatnonzero(target_values == 1)
    _WORKER_NEGATIVE_INDICES = np.flatnonzero(target_values == 0)
    _WORKER_THREAD_LIMITER = threadpool_limits(limits=thread_limit)


def _fit_one_bag(
    arguments: tuple[int, int, float],
) -> tuple[Pipeline, float, float]:
    bag_index, seed, negative_ratio = arguments
    if (
        _WORKER_X is None
        or _WORKER_Y is None
        or _WORKER_POSITIVE_INDICES is None
        or _WORKER_NEGATIVE_INDICES is None
    ):
        raise RuntimeError("Training worker initializer did not run.")

    bag_start = perf_counter()
    rng = np.random.default_rng(seed)
    negative_count = min(
        len(_WORKER_NEGATIVE_INDICES),
        max(1, math.ceil(len(_WORKER_POSITIVE_INDICES) * negative_ratio)),
    )
    sampled_negative_indices = rng.choice(
        _WORKER_NEGATIVE_INDICES,
        size=negative_count,
        replace=False,
    )
    bag_indices = np.concatenate(
        (_WORKER_POSITIVE_INDICES, sampled_negative_indices)
    )
    rng.shuffle(bag_indices)
    X_bag = _WORKER_X.iloc[bag_indices]
    y_bag = _WORKER_Y.iloc[bag_indices]
    bag_seconds = perf_counter() - bag_start

    fit_start = perf_counter()
    model = create_model_template(seed)
    model.fit(X_bag, y_bag)
    fit_seconds = perf_counter() - fit_start
    del X_bag, y_bag
    print(
        f"Bag {bag_index + 1}: {len(bag_indices):,} qator, "
        f"{fit_seconds:.2f} s fit",
        flush=True,
    )
    return model, bag_seconds, fit_seconds


def fit_model_bags(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    worker_count: int,
    model_count: int,
    negative_ratio: float,
    physical_cpus: int,
) -> tuple[list[Pipeline], dict[str, float]]:
    thread_limit = max(1, physical_cpus // worker_count)
    start_method = "fork" if sys.platform.startswith("linux") else "spawn"
    context = mp.get_context(start_method)
    tasks = [
        (index, RANDOM_STATE + index * 1_000_003, negative_ratio)
        for index in range(model_count)
    ]
    wall_start = perf_counter()
    with context.Pool(
        processes=worker_count,
        initializer=_initialize_worker,
        initargs=(X_train, y_train, thread_limit),
    ) as pool:
        results = pool.map(_fit_one_bag, tasks, chunksize=1)
    wall_seconds = perf_counter() - wall_start

    models = [result[0] for result in results]
    timings = {
        "bag_cpu_seconds": sum(result[1] for result in results),
        "fit_cpu_seconds": sum(result[2] for result in results),
        "fit_wall_seconds": wall_seconds,
    }
    return models, timings


def _positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if positive_indices.size != 1:
        raise ValueError("O‘qitilgan modelda fraud sinfi (1) topilmadi.")
    return model.predict_proba(X)[:, int(positive_indices[0])]


def ensemble_probabilities(
    models: Sequence[Pipeline],
    X: pd.DataFrame,
    worker_count: int,
    physical_cpus: int,
) -> np.ndarray:
    if not models:
        raise ValueError("Kamida bitta o‘qitilgan model kerak.")

    thread_limit = max(1, physical_cpus // worker_count)
    with threadpool_limits(limits=thread_limit):
        individual_probabilities = Parallel(
            n_jobs=worker_count,
            prefer="threads",
        )(
            delayed(_positive_probability)(model, X)
            for model in models
        )
    return np.mean(np.stack(individual_probabilities, axis=0), axis=0)


def select_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )
    if thresholds.size == 0:
        return 0.50

    numerator = 2.0 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def calculate_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("int8")
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }


def print_test_metrics(
    y_test: pd.Series,
    test_probabilities: np.ndarray,
    selected_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    default_metrics = calculate_metrics(y_test, test_probabilities, 0.50)
    selected_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        selected_threshold,
    )
    print("\nTEST METRIKALARI")
    print(
        f"{'Threshold':<22} {'ROC-AUC':>9} {'PR-AUC':>9} "
        f"{'Precision':>10} {'Recall':>9} {'F1':>9}"
    )
    for label, metrics in (
        ("Standart 0.50", default_metrics),
        ("Validation F1", selected_metrics),
    ):
        print(
            f"{label:<22} {metrics['roc_auc']:>9.4f} "
            f"{metrics['pr_auc']:>9.4f} {metrics['precision']:>10.4f} "
            f"{metrics['recall']:>9.4f} {metrics['f1']:>9.4f}"
        )
        print(f"  threshold: {metrics['threshold']:.6f}")
        print(f"  confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")
    return default_metrics, selected_metrics


def print_timing_table(timings: dict[str, float]) -> None:
    print("\nVAQT JADVALI")
    print(f"{'Bosqich':<30} {'Vaqt (sekund)':>15}")
    print("-" * 47)
    labels = (
        ("Load", "load_seconds"),
        ("Split", "split_seconds"),
        ("Bag yaratish (CPU jami)", "bag_cpu_seconds"),
        ("Fit (CPU jami)", "fit_cpu_seconds"),
        ("Fit (wall)", "fit_wall_seconds"),
        ("Predict", "predict_seconds"),
        ("Save", "save_seconds"),
        ("Jami (wall)", "total_seconds"),
    )
    for label, key in labels:
        print(f"{label:<30} {timings.get(key, 0.0):>15.2f}")


def save_model_artifacts(
    models: Sequence[Pipeline],
    threshold: float,
    validation_f1: float,
    model_path: Path,
    metadata_path: Path,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_name(
        f"{model_path.stem}.{os.getpid()}.tmp{model_path.suffix}"
    )
    try:
        joblib.dump(list(models), temporary_model_path)
        os.replace(temporary_model_path, model_path)
    finally:
        temporary_model_path.unlink(missing_ok=True)

    metadata = {
        "fraud_threshold": float(threshold),
        "threshold_selected_by": "validation_f1",
        "validation_f1": float(validation_f1),
        "raw_feature_columns": list(RAW_FEATURE_COLUMNS),
        "engineered_feature_columns": list(ENGINEERED_FEATURE_COLUMNS),
    }
    temporary_metadata_path = metadata_path.with_name(
        f"{metadata_path.stem}.{os.getpid()}.tmp{metadata_path.suffix}"
    )
    try:
        with temporary_metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_metadata_path, metadata_path)
    finally:
        temporary_metadata_path.unlink(missing_ok=True)


def _validate_pipeline_inputs(models: Sequence[Pipeline]) -> None:
    expected_names = list(RAW_FEATURE_COLUMNS)
    for index, model in enumerate(models):
        names = getattr(model, "feature_names_in_", None)
        if names is None or list(names) != expected_names:
            raise ValueError(
                f"Model {index} raw feature_names_in_ mos emas: {names!r}"
            )
        if list(model.classes_) != [0, 1]:
            raise ValueError(
                f"Model {index} classes_ [0, 1] bo‘lishi kerak."
            )


def train_model(
    data_path: Path = DATASET_PATH,
    worker_count: int | None = None,
    negative_ratio: float = NEG_RATIO_DEFAULT,
    use_cache: bool = True,
    benchmark: bool = False,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    benchmark_path: Path | None = None,
) -> list[Pipeline] | None:
    if not math.isfinite(negative_ratio) or negative_ratio <= 0:
        raise ValueError("--neg-ratio musbat va chekli son bo‘lishi kerak.")

    total_start = perf_counter()
    model_path = Path(model_path) if model_path is not None else MODEL_PATH
    metadata_path = (
        Path(metadata_path) if metadata_path is not None else MODEL_META_PATH
    )
    benchmark_path = (
        Path(benchmark_path) if benchmark_path is not None else BENCHMARK_PATH
    )
    physical_cpus = available_physical_cpus()
    requested_workers = physical_cpus if worker_count is None else worker_count
    if requested_workers < 1:
        raise ValueError("--workers 1 yoki undan katta bo‘lishi kerak.")
    maximum_workers = min(requested_workers, physical_cpus)
    if requested_workers > physical_cpus:
        print(
            f"--workers {requested_workers} qiymati mavjud "
            f"{physical_cpus} fizik CPU bilan cheklanadi."
        )

    load_start = perf_counter()
    data = load_training_data(data_path, use_cache=use_cache)
    load_seconds = perf_counter() - load_start

    split_start = perf_counter()
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    ) = split_training_data(data)
    split_seconds = perf_counter() - split_start
    print(
        f"Qatorlar: train={len(y_train):,}, "
        f"validation={len(y_validation):,}, test={len(y_test):,}"
    )
    del data

    if benchmark:
        return run_benchmark(
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            X_test=X_test,
            y_test=y_test,
            maximum_workers=maximum_workers,
            physical_cpus=physical_cpus,
            negative_ratio=negative_ratio,
            load_seconds=load_seconds,
            split_seconds=split_seconds,
            total_start=total_start,
            benchmark_path=benchmark_path,
        )

    worker_count = maximum_workers
    model_count = worker_count
    models, fit_timings = fit_model_bags(
        X_train,
        y_train,
        worker_count,
        model_count,
        negative_ratio,
        physical_cpus,
    )
    _validate_pipeline_inputs(models)

    predict_start = perf_counter()
    validation_probabilities = ensemble_probabilities(
        models,
        X_validation,
        worker_count,
        physical_cpus,
    )
    threshold = select_f1_threshold(
        y_validation,
        validation_probabilities,
    )
    validation_f1 = f1_score(
        y_validation,
        validation_probabilities >= threshold,
        zero_division=0,
    )
    print(
        f"\nValidation F1 bo‘yicha threshold: {threshold:.6f} "
        f"(validation F1={validation_f1:.4f})"
    )

    test_probabilities = ensemble_probabilities(
        models,
        X_test,
        worker_count,
        physical_cpus,
    )
    predict_seconds = perf_counter() - predict_start
    _, selected_metrics = print_test_metrics(
        y_test,
        test_probabilities,
        threshold,
    )

    save_start = perf_counter()
    save_model_artifacts(
        models,
        threshold,
        float(validation_f1),
        Path(model_path),
        Path(metadata_path),
    )
    save_seconds = perf_counter() - save_start
    total_seconds = perf_counter() - total_start
    timings = {
        "load_seconds": load_seconds,
        "split_seconds": split_seconds,
        **fit_timings,
        "predict_seconds": predict_seconds,
        "save_seconds": save_seconds,
        "total_seconds": total_seconds,
    }
    print_timing_table(timings)
    print(f"\nModel saqlandi: {model_path}")
    print(f"Threshold metadata saqlandi: {metadata_path}")
    print(
        "Test PR-AUC: "
        f"{selected_metrics['pr_auc']:.4f}; tanlangan threshold "
        f"{threshold:.6f} dagi precision/recall/F1: "
        f"{selected_metrics['precision']:.4f}/"
        f"{selected_metrics['recall']:.4f}/"
        f"{selected_metrics['f1']:.4f}"
    )
    return models


def _worker_levels(maximum_workers: int) -> list[int]:
    levels = [1]
    while levels[-1] * 2 < maximum_workers:
        levels.append(levels[-1] * 2)
    if levels[-1] != maximum_workers:
        levels.append(maximum_workers)
    return levels


def run_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    maximum_workers: int,
    physical_cpus: int,
    negative_ratio: float,
    load_seconds: float,
    split_seconds: float,
    total_start: float,
    benchmark_path: Path,
) -> None:
    worker_levels = _worker_levels(maximum_workers)
    model_count = max(worker_levels)
    rows: list[dict[str, float | int]] = []
    baseline_seconds: float | None = None

    print(
        f"\nBenchmark: {model_count} ta bir xil model "
        f"{worker_levels} worker sonlarida o‘qitiladi."
    )
    for workers in worker_levels:
        run_start = perf_counter()
        models, fit_timings = fit_model_bags(
            X_train,
            y_train,
            workers,
            model_count,
            negative_ratio,
            physical_cpus,
        )
        _validate_pipeline_inputs(models)

        predict_start = perf_counter()
        validation_probabilities = ensemble_probabilities(
            models,
            X_validation,
            workers,
            physical_cpus,
        )
        threshold = select_f1_threshold(
            y_validation,
            validation_probabilities,
        )
        test_probabilities = ensemble_probabilities(
            models,
            X_test,
            workers,
            physical_cpus,
        )
        predict_seconds = perf_counter() - predict_start
        total_run_seconds = perf_counter() - run_start
        if baseline_seconds is None:
            baseline_seconds = total_run_seconds
        speedup = baseline_seconds / total_run_seconds
        efficiency = speedup / workers
        test_metrics = calculate_metrics(y_test, test_probabilities, threshold)
        rows.append(
            {
                "workers": workers,
                "models": model_count,
                "load_seconds": load_seconds,
                "split_seconds": split_seconds,
                "bag_cpu_seconds": fit_timings["bag_cpu_seconds"],
                "fit_cpu_seconds": fit_timings["fit_cpu_seconds"],
                "fit_wall_seconds": fit_timings["fit_wall_seconds"],
                "predict_seconds": predict_seconds,
                "total_seconds": total_run_seconds,
                "speedup": speedup,
                "efficiency": efficiency,
                "pr_auc": test_metrics["pr_auc"],
                "selected_threshold": threshold,
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
            }
        )
        print(
            f"workers={workers:>3}, total={total_run_seconds:>8.2f}s, "
            f"speedup={speedup:>6.2f}x, efficiency={efficiency:>6.2%}, "
            f"PR-AUC={test_metrics['pr_auc']:.4f}, "
            f"threshold={threshold:.6f}, "
            f"P/R/F1={test_metrics['precision']:.4f}/"
            f"{test_metrics['recall']:.4f}/{test_metrics['f1']:.4f}"
        )
        del models

    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    with benchmark_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSCALING JADVALI")
    print(
        f"{'Workers':>8} {'Models':>8} {'Total (s)':>12} "
        f"{'Speedup':>10} {'Efficiency':>12}"
    )
    for row in rows:
        print(
            f"{row['workers']:>8} {row['models']:>8} "
            f"{row['total_seconds']:>12.2f} {row['speedup']:>9.2f}x "
            f"{row['efficiency']:>11.2%}"
        )
    final_row = rows[-1]
    print_timing_table(
        {
            "load_seconds": load_seconds,
            "split_seconds": split_seconds,
            "bag_cpu_seconds": float(final_row["bag_cpu_seconds"]),
            "fit_cpu_seconds": float(final_row["fit_cpu_seconds"]),
            "fit_wall_seconds": float(final_row["fit_wall_seconds"]),
            "predict_seconds": float(final_row["predict_seconds"]),
            "total_seconds": perf_counter() - total_start,
        }
    )
    print(f"CSV: {benchmark_path}")
    print(f"Benchmark jami wall vaqti: {perf_counter() - total_start:.2f} s")
    print("Benchmark rejimi model.pkl va model_meta.json fayllarini yozmadi.")
    return None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fraud modelni CPU bagging bilan tez o‘qitish"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATASET_PATH,
        help="PaySim CSV fayli",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel CPU workerlar soni (standart: mavjud fizik yadrolar)",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=NEG_RATIO_DEFAULT,
        help="Har bir model uchun oddiy/fraud tranzaksiyalar nisbati",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Parquet keshni o‘qimaslik va yozmaslik",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="1, 2, 4, ... workerlar bilan scaling benchmarkini bajarish",
    )
    arguments = parser.parse_args(argv)
    if arguments.workers is not None and arguments.workers < 1:
        parser.error("--workers 1 yoki undan katta bo‘lishi kerak")
    if not math.isfinite(arguments.neg_ratio) or arguments.neg_ratio <= 0:
        parser.error("--neg-ratio musbat va chekli son bo‘lishi kerak")

    train_model(
        data_path=arguments.data,
        worker_count=arguments.workers,
        negative_ratio=arguments.neg_ratio,
        use_cache=not arguments.no_cache,
        benchmark=arguments.benchmark,
    )


if __name__ == "__main__":
    main()
