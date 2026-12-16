import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.dataset_builder import create_grouped_splits, generate_pilot_dataset
from src.features import featurize_sequences


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "confusion_matrix": cm,
    }


def run_training_pipeline(
    dataset_csv: str | None = None,
    k_values: list[int] = [2, 3],
    output_dir: str = "models",
    results_dir: str = "results",
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_csv) if dataset_csv else generate_pilot_dataset()
    train_df, test_df = create_grouped_splits(df, group_col="chrom", test_size=0.2, random_state=42)

    X_train = featurize_sequences(train_df["sequence"].tolist(), k_values=k_values)
    y_train = train_df["label"].values
    groups_train = train_df["chrom"].values

    X_test = featurize_sequences(test_df["sequence"].tolist(), k_values=k_values)
    y_test = test_df["label"].values

    models = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "LinearSVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000), cv=3)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups_train))))
    comparison_results = {}
    best_model_name = None
    best_pr_auc = -1.0

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, groups=groups_train, cv=gkf, scoring="f1")
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob)
        metrics["cv_f1_mean"] = round(float(np.mean(cv_scores)), 4)
        comparison_results[name] = metrics

        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_model_name = name

    best_model = models[best_model_name]

    background = shap.sample(X_train, min(50, len(X_train)), random_state=42)
    explainer = shap.Explainer(
        lambda x: best_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1], background
    )
    shap_values_sample = explainer(X_test.iloc[: min(30, len(X_test))])
    global_importance = dict(
        sorted(
            zip(X_train.columns, np.abs(shap_values_sample.values).mean(axis=0)),
            key=lambda item: item[1],
            reverse=True,
        )[:15]
    )

    artifact = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_names": list(X_train.columns),
        "k_values": k_values,
        "expected_length": int(df["sequence"].str.len().mode()[0]),
        "organism": str(df["organism"].iloc[0]),
        "assembly": str(df["assembly"].iloc[0]),
        "background_data": background,
        "metrics": comparison_results,
        "global_shap_top15": {k: round(float(v), 5) for k, v in global_importance.items()},
    }

    joblib.dump(artifact, Path(output_dir) / "genevision_model.joblib")
    (Path(results_dir) / "evaluation_summary.json").write_text(
        json.dumps(comparison_results, indent=2), encoding="utf-8"
    )
    print(f"Saved best model ({best_model_name}) to {output_dir}/genevision_model.joblib")
    return artifact


if __name__ == "__main__":
    run_training_pipeline()
