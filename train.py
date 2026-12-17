"""Train and evaluate house-price regression models on Kaggle's House Prices data.

Expected input: data/train.csv from the Kaggle House Prices competition.
The target column is SalePrice. Outputs are written to outputs/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def make_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=18, min_samples_leaf=2, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_features=0.8,
            min_samples_leaf=1,
            n_jobs=1,
            random_state=42,
        ),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=2,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            n_jobs=1,
            random_state=42,
        )
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required for the requested model. Install dependencies "
            "with: pip install -r requirements.txt"
        ) from exc
    return models


def evaluate(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, predictions)
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, predictions)),
    }


def train_models(data_path: Path, output_dir: Path, test_size: float) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download Kaggle's train.csv first; "
            "see README.md."
        )

    data = pd.read_csv(data_path)
    target = "SalePrice"
    if target not in data.columns:
        raise ValueError(f"Expected target column '{target}' in {data_path}")

    # Id is an identifier rather than a predictive property feature.
    X = data.drop(columns=[target, "Id"], errors="ignore")
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, float | str]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, estimator in make_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor(X_train)), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate(y_test, predictions)
        results.append({"Model": name, **metrics})
        fitted_models[name] = pipeline

    metrics_frame = pd.DataFrame(results).sort_values("RMSE")
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)

    best_name = str(metrics_frame.iloc[0]["Model"])
    joblib.dump(fitted_models[best_name], output_dir / "best_model.joblib")
    with (output_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_model": best_name,
                "target": target,
                "test_size": test_size,
                "random_state": 42,
                "rows": int(len(data)),
                "features_before_encoding": int(X.shape[1]),
            },
            file,
            indent=2,
        )
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    metrics = train_models(args.data, args.output_dir, args.test_size)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"\nSaved metrics and the best model to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
