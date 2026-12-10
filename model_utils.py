import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RF_THRESHOLD = 0.20
DEFAULT_THRESHOLD = 0.50

MODEL_THRESHOLDS = {
    "Random Forest": RF_THRESHOLD,
    "Logistic Regression": DEFAULT_THRESHOLD,
    "Gradient Boosting": DEFAULT_THRESHOLD,
}

LEAKAGE_AND_ID_COLS = [
    "step",
    "nameOrig",
    "nameDest",
    "newbalanceOrig",
    "newbalanceDest",
]


def load_data(path: str) -> pd.DataFrame:
    """Load and minimally clean the PayShield mobile financial dataset."""
    df = pd.read_csv(path)

    numeric_cols = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create pre-transaction features and drop post-transaction leakage columns."""
    data = df.copy()

    amount = data["amount"].fillna(0.0)
    oldbalance_org = data["oldbalanceOrg"].fillna(0.0)
    oldbalance_dest = data["oldbalanceDest"].fillna(0.0)

    data["amount_to_oldbalance_ratio"] = amount / (oldbalance_org + 1.0)
    data["is_full_balance_request"] = (
        (oldbalance_org > 0) & (amount >= oldbalance_org)
    ).astype(int)
    data["zero_oldbalance_orig"] = (oldbalance_org == 0).astype(int)
    data["zero_oldbalance_dest"] = (oldbalance_dest == 0).astype(int)

    if "is_merchant_dest" not in data.columns:
        if "nameDest" in data.columns:
            data["is_merchant_dest"] = (
                data["nameDest"].astype(str).str.startswith("M").astype(int)
            )
        else:
            data["is_merchant_dest"] = 0

    cols_to_drop = [col for col in LEAKAGE_AND_ID_COLS if col in data.columns]
    if cols_to_drop:
        data = data.drop(columns=cols_to_drop)

    return data


def prepare_features(df: pd.DataFrame):
    """Prepare feature matrix X, target y, and preprocessing metadata."""
    data = add_features(df)

    if "isFraud" not in data.columns:
        raise ValueError("The dataset must contain an 'isFraud' column.")

    X = data.drop(columns=["isFraud"])
    y = data["isFraud"].astype(int)

    numeric_cols = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
                sparse_output=False,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    metadata = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_columns": X.columns.tolist(),
        "preprocessor": preprocessor,
        "model_thresholds": MODEL_THRESHOLDS,
    }

    return X, y, metadata


def build_models():
    """Return the three classification models evaluated in the notebook."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            random_state=42,
        ),
    }


def train_models(X, y, metadata):
    """Split first, cross-validate on training data only, evaluate once on holdout, then refit deployment models."""
    # 1. Split data into training and test sets BEFORE any CV or model selection
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = build_models()
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # 2. Perform 5-fold cross-validation on training data only
    results = []
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", clone(metadata["preprocessor"])),
            ("model", estimator),
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=[
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            ],
            n_jobs=-1,
        )

        results.append({
            "Model": name,
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1": scores["test_f1"].mean(),
            "ROC AUC": scores["test_roc_auc"].mean(),
            "PR-AUC": scores["test_average_precision"].mean(),
        })

    # 3. Select the best model using training CV PR-AUC
    results = (
        pd.DataFrame(results)
        .sort_values("PR-AUC", ascending=False)
        .reset_index(drop=True)
    )
    best_model = results.iloc[0]["Model"]

    # 4. Fit the selected model on training data and evaluate ONCE on the untouched holdout test set
    eval_pipeline = Pipeline([
        ("preprocessor", clone(metadata["preprocessor"])),
        ("model", build_models()[best_model]),
    ])
    eval_pipeline.fit(X_train, y_train)

    eval_threshold = MODEL_THRESHOLDS.get(best_model, DEFAULT_THRESHOLD)
    test_prob = eval_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= eval_threshold).astype(int)

    test_data = {
        "model": best_model,
        "threshold": eval_threshold,
        "precision": precision_score(y_test, test_pred),
        "recall": recall_score(y_test, test_pred),
        "f1": f1_score(y_test, test_pred),
        "roc_auc": roc_auc_score(y_test, test_prob),
        "pr_auc": average_precision_score(y_test, test_prob),
        "test_size": len(y_test),
        "train_size": len(y_train),
    }

    # 5. Refit deployment models on all available data (kept conceptually separate from holdout evaluation)
    fitted_models = {}
    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", clone(metadata["preprocessor"])),
            ("model", estimator),
        ])
        pipeline.fit(X, y)
        fitted_models[name] = pipeline

    fitted_preprocessor = fitted_models[best_model].named_steps["preprocessor"]
    try:
        feature_names = fitted_preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = []

    metadata["feature_names"] = feature_names

    return {
        "models": fitted_models,
        "X": X,
        "y": y,
        "metadata": metadata,
        "results": results,
        "best_model": best_model,
        "test_data": test_data,
    }


def get_prediction_frame(tx_df, model, metadata, model_name="Random Forest", threshold=None):
    """Return class prediction and fraud probability for a single transaction."""
    prepared = add_features(tx_df)

    if "isFraud" in prepared.columns:
        prepared = prepared.drop(columns=["isFraud"])

    expected_cols = metadata.get("feature_columns")
    if expected_cols:
        prepared = prepared.reindex(columns=expected_cols)

    if threshold is None:
        active_threshold = MODEL_THRESHOLDS.get(model_name, DEFAULT_THRESHOLD)
    else:
        active_threshold = float(threshold)

    probability = float(model.predict_proba(prepared)[0, 1])
    prediction = int(probability >= active_threshold)

    return prediction, probability


def get_feature_importance(model, feature_names):
    """Return signed coefficients (Logistic Regression) or feature importances (tree models)."""
    estimator = model.named_steps["model"]

    if hasattr(estimator, "coef_"):
        values = estimator.coef_[0]
        metric_col = "Coefficient"
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        metric_col = "Importance"
    else:
        return None

    n = min(len(values), len(feature_names))
    result = pd.DataFrame({
        "Feature": feature_names[:n],
        metric_col: values[:n],
    })

    return result.sort_values(
        metric_col,
        key=lambda s: s.abs(),
        ascending=False,
    ).reset_index(drop=True)