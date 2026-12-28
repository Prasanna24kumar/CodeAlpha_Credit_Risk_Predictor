from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Prevent tkinter threading errors on Windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore")

RANDOM_STATE = 2026
CACHE_DIR = Path("dataset_cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_FILE = CACHE_DIR / "german_credit_data.csv"


def load_credit_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Fetch UCI Statlog German Credit dataset (id=144) with local CSV caching."""
    if CACHE_FILE.exists():
        df = pd.read_csv(CACHE_FILE)
        y = df["credit_risk_label"].astype(int)
        X = df.drop(columns=["credit_risk_label"])
        return X, y

    dataset = fetch_ucirepo(id=144)
    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.iloc[:, 0]

    # UCI coding: 1 = Good credit (Low risk), 2 = Bad credit (High risk)
    # Normalize to: 1 = Creditworthy (Low risk), 0 = High risk
    y = (pd.to_numeric(y_raw, errors="coerce") == 1).astype(int)

    combined = X.copy()
    combined["credit_risk_label"] = y.values
    combined.to_csv(CACHE_FILE, index=False)
    return X, y


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create domain-inspired financial stability features."""
    df = X.copy()

    # Attribute2 = Duration (months), Attribute5 = Credit amount, Attribute13 = Age (years)
    if "Attribute5" in df.columns:
        amt = pd.to_numeric(df["Attribute5"], errors="coerce").clip(lower=1)
        df["log_credit_amount"] = np.log1p(amt)

    if "Attribute2" in df.columns and "Attribute13" in df.columns:
        dur = pd.to_numeric(df["Attribute2"], errors="coerce").fillna(0)
        age = pd.to_numeric(df["Attribute13"], errors="coerce").clip(lower=1)
        df["duration_to_age_ratio"] = dur / age

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Leak-free preprocessing pipeline for numeric and categorical attributes."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [col for col in X.columns if col not in num_cols]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def get_classifiers() -> Dict[str, object]:
    """Return classification models for credit risk benchmarking."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def save_roc_plot(
    roc_data: List[Tuple[str, np.ndarray, np.ndarray, float]], output_path: Path
) -> None:
    plt.figure(figsize=(8, 6))
    colors = ["#008080", "#E67E22", "#2C3E50"]
    for idx, (name, fpr, tpr, auc_val) in enumerate(roc_data):
        plt.plot(
            fpr,
            tpr,
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=f"{name} (AUC = {auc_val:.3f})",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.title("Credit Risk Model Comparison — ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_confusion_matrix_plot(
    model_name: str, cm: np.ndarray, output_path: Path
) -> None:
    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="BuGn",
        xticklabels=["High Risk (0)", "Creditworthy (1)"],
        yticklabels=["High Risk (0)", "Creditworthy (1)"],
    )
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_feature_importance_plot(
    pipeline: Pipeline, output_path: Path, top_n: int = 10
) -> None:
    preprocessor: ColumnTransformer = pipeline.named_steps["prep"]
    model: RandomForestClassifier = pipeline.named_steps["clf"]

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    feat_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(8.5, 5.5))
    sns.barplot(data=feat_df, x="Importance", y="Feature", palette="viridis")
    plt.title(f"Top {top_n} Predictive Features — Random Forest")
    plt.xlabel("Feature Importance Score")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    X_raw, y = load_credit_data()
    X = engineer_features(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classifiers = get_classifiers()

    results: List[Dict[str, object]] = []
    roc_data: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

    best_auc = -1.0
    best_model_name = ""
    best_cm: np.ndarray | None = None
    rf_pipeline: Pipeline | None = None

    for name, model in classifiers.items():
        preprocessor = build_preprocessor(X_train)
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", model)])

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        test_auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append(
            {
                "Model": name,
                "CV_ROC_AUC": round(float(np.mean(cv_auc)), 4),
                "Test_Precision": round(float(precision), 4),
                "Test_Recall": round(float(recall), 4),
                "Test_F1": round(float(f1), 4),
                "Test_ROC_AUC": round(float(test_auc), 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data.append((name, fpr, tpr, float(test_auc)))

        if test_auc > best_auc:
            best_auc = float(test_auc)
            best_model_name = name
            best_cm = confusion_matrix(y_test, y_pred)

        if name == "Random Forest":
            rf_pipeline = pipe

        print(f"\n=== {name} ===")
        print(
            f"CV ROC-AUC: {np.mean(cv_auc):.3f} | Test ROC-AUC: {test_auc:.3f} | F1: {f1:.3f}"
        )
        print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    summary_df = pd.DataFrame(results).sort_values(by="Test_ROC_AUC", ascending=False)
    summary_df.to_csv("results_comparison.csv", index=False)

    save_roc_plot(roc_data, Path("model_roc_curves.png"))
    if best_cm is not None:
        save_confusion_matrix_plot(best_model_name, best_cm, Path("best_model_cm.png"))
    if rf_pipeline is not None:
        save_feature_importance_plot(rf_pipeline, Path("top_features_importance.png"))

    print("\nSaved results_comparison.csv and all 3 evaluation charts.")

if __name__ == "__main__":
  main()