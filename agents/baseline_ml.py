"""Baseline 2 & Tier-1 Triage Router: Multi-model ML suite.

Trains and compares:
- LogisticRegression (linear TF-IDF baseline)
- RandomForestClassifier (bagging ensemble)
- XGBClassifier (gradient-boosted trees — default Tier-1 router)
- IsolationForest (unsupervised zero-day anomaly detector)

All supervised models output calibrated-ready `p_benign` and `p_anomaly` probabilities
used by the Two-Tier Hybrid Confidence Gate.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data.generate_logs import load_jsonl
from data.schema import TelemetryEvent

ModelName = Literal["xgboost", "random_forest", "logreg", "isolation_forest"]
FeatureSet = Literal["combined", "tfidf_only", "structured_only"]
DEFAULT_ARTIFACT_DIR = Path("artifacts")


@dataclass(frozen=True)
class MLPrediction:
    model_name: str
    is_anomaly: bool
    p_anomaly: float
    p_benign: float
    confidence: float
    latency_ms: float


def events_to_dataframe(events: list[TelemetryEvent]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "raw_log": e.raw_log,
                "source": e.source,
                "dst_port": float(e.dst_port),
                "status_code": float(e.status_code),
                "latency_ms": float(e.latency_ms),
                "rule_level": float(e.rule_level),
            }
            for e in events
        ]
    )


def _build_preprocessor(feature_set: FeatureSet = "combined") -> ColumnTransformer:
    transformers = []
    if feature_set in ("combined", "tfidf_only"):
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=2000,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b|[%=:/\-']+",
                ),
                "raw_log",
            )
        )
    if feature_set in ("combined", "structured_only"):
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["source"]))
        transformers.append(
            ("num", StandardScaler(), ["dst_port", "status_code", "latency_ms", "rule_level"])
        )
    return ColumnTransformer(transformers=transformers)


def build_model_pipeline(
    model_name: ModelName, seed: int = 42, feature_set: FeatureSet = "combined"
) -> Pipeline:
    pre = _build_preprocessor(feature_set=feature_set)
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        clf = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        )
    elif model_name == "isolation_forest":
        clf = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")
    return Pipeline([("pre", pre), ("clf", clf)])


class Tier1MLRouter:
    """Wrapper around a trained scikit-learn pipeline with timing & confidence helpers."""

    def __init__(self, model_name: ModelName, pipeline: Pipeline):
        self.model_name = model_name
        self.pipeline = pipeline

    def fit(self, train_events: list[TelemetryEvent]) -> Tier1MLRouter:
        df = events_to_dataframe(train_events)
        if self.model_name == "isolation_forest":
            # Fit unsupervised detector solely on benign operational telemetry
            benign_mask = np.array([not e.is_anomaly for e in train_events])
            self.pipeline.fit(df.loc[benign_mask])
        else:
            y = np.array([1 if e.is_anomaly else 0 for e in train_events])
            self.pipeline.fit(df, y)
        return self

    def predict_event(self, event: TelemetryEvent) -> MLPrediction:
        df = events_to_dataframe([event])
        t0 = time.perf_counter()
        if self.model_name == "isolation_forest":
            raw_pred = int(self.pipeline.predict(df)[0])  # -1 anomaly, +1 benign
            score = float(self.pipeline.decision_function(df)[0])  # higher = more normal
            # Squash decision_function into [0, 1] benign score heuristically
            p_benign = float(1.0 / (1.0 + np.exp(-8.0 * score)))
            p_anomaly = 1.0 - p_benign
            is_anom = raw_pred == -1
        else:
            probs = self.pipeline.predict_proba(df)[0]
            p_benign = float(probs[0])
            p_anomaly = float(probs[1])
            is_anom = p_anomaly >= 0.5
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        confidence = max(p_benign, p_anomaly)
        return MLPrediction(
            model_name=self.model_name,
            is_anomaly=is_anom,
            p_anomaly=p_anomaly,
            p_benign=p_benign,
            confidence=confidence,
            latency_ms=elapsed_ms,
        )

    def predict_batch(self, events: list[TelemetryEvent]) -> list[MLPrediction]:
        return [self.predict_event(e) for e in events]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model_name": self.model_name, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: Path) -> Tier1MLRouter:
        payload = joblib.load(path)
        return cls(model_name=payload["model_name"], pipeline=payload["pipeline"])


def train_all_models(
    train_path: Path = Path("data/train_logs.jsonl"),
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    seed: int = 42,
) -> dict[str, Path]:
    events = load_jsonl(train_path)
    saved: dict[str, Path] = {}
    for name in ("logreg", "random_forest", "xgboost", "isolation_forest"):
        router = Tier1MLRouter(name, build_model_pipeline(name, seed=seed))  # type: ignore[arg-type]
        router.fit(events)
        out = artifact_dir / f"tier1_{name}.joblib"
        router.save(out)
        saved[name] = out
        print(f"Trained & saved {name} -> {out}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tier-1 ML triage models.")
    parser.add_argument("--train", action="store_true", help="Train all baseline ML models.")
    parser.add_argument("--train-path", type=Path, default=Path("data/train_logs.jsonl"))
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train:
        train_all_models(args.train_path, args.artifact_dir, args.seed)


if __name__ == "__main__":
    main()
