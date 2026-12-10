from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model_utils import (
    DEFAULT_THRESHOLD,
    MODEL_THRESHOLDS,
    RF_THRESHOLD,
    add_features,
    get_feature_importance,
    get_prediction_frame,
    load_data,
    prepare_features,
    train_models,
)

st.set_page_config(
    page_title="PayShield Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ PayShield: Mobile Financial Fraud Detection")
st.caption(
    "Machine-learning application based on the PayShield Fraud Detection notebook "
    "(pre-transaction features and a Random Forest decision threshold of 0.20)."
)

CANDIDATE_DATA_PATHS = [
    "dataset/Fraud_Analysis_Dataset.csv",
    "data/Fraud_Analysis_Dataset.csv",
    "../dataset/Fraud_Analysis_Dataset.csv",
    "Fraud_Analysis_Dataset.csv",
]


def resolve_data_path() -> str:
    for path in CANDIDATE_DATA_PATHS:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Fraud_Analysis_Dataset.csv was not found.")


@st.cache_data
def get_data():
    return load_data(resolve_data_path())


@st.cache_resource
def get_models():
    df = get_data()
    X, y, metadata = prepare_features(df)
    return train_models(X, y, metadata)


try:
    raw_df = get_data()
except FileNotFoundError:
    st.error(
        "Fraud_Analysis_Dataset.csv was not found. "
        "Place the CSV file inside `dataset/` (or `data/`) and restart the app."
    )
    st.stop()

trained = get_models()
models = trained["models"]
X = trained["X"]
y = trained["y"]
metadata = trained["metadata"]
results = trained["results"]
test_data = trained["test_data"]

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to",
        ["Dashboard", "Predict Transaction", "Model Performance", "Data Explorer"],
    )

    st.divider()
    st.info(
        "Fraud detection is framed as binary classification: "
        "Legitimate = 0, Fraud = 1. Only pre-transaction features are used. "
        f"The {RF_THRESHOLD:.2f} threshold was tuned specifically for Random Forest; "
        f"{DEFAULT_THRESHOLD:.2f} is used as an unoptimised default for other models."
    )

if page == "Dashboard":
    st.subheader("Fraud & Transaction Overview")
    st.caption(
        "Note: The summary figures and charts below describe the complete source dataset "
        f"({len(raw_df):,} transactions), not the held-out test set."
    )

    c1, c2, c3, c4 = st.columns(4)
    fraud_rate = raw_df["isFraud"].mean() * 100
    fraud_count = int(raw_df["isFraud"].sum())
    median_fraud_amt = raw_df.loc[raw_df["isFraud"] == 1, "amount"].median()

    c1.metric("Transactions", f"{len(raw_df):,}")
    c2.metric("Fraud Rate", f"{fraud_rate:.2f}% ({fraud_count:,})")
    c3.metric("Avg Amount", f"{raw_df['amount'].mean():,.0f}")
    c4.metric("Median Fraud Amount", f"{median_fraud_amt:,.0f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Fraud Distribution")
        plot_df = raw_df.copy()
        plot_df["Class"] = plot_df["isFraud"].map({0: "Legitimate", 1: "Fraud"})
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(data=plot_df, x="Class", ax=ax)
        ax.set_xlabel("Transaction Class")
        ax.set_ylabel("Transactions")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("### Fraud Rate by Transaction Type")
        type_fraud = (
            raw_df.groupby("type")["isFraud"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        type_fraud.plot(kind="bar", ax=ax)
        ax.set_ylabel("Fraud Rate (%)")
        ax.set_xlabel("Transaction Type")
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Key observations")
    st.write(
        "- Fraud in this dataset occurs exclusively in **TRANSFER** and **CASH_OUT** transactions."
    )
    st.write(
        "- Post-transaction balances (`newbalanceOrig`, `newbalanceDest`) are excluded to prevent target leakage; "
        "only pre-transaction signals are used."
    )
    st.write(
        "- **PR-AUC** and **Recall** are emphasized over raw accuracy because missing a fraudulent transfer is costly."
    )
    st.write(
        "- Dataset limitation: legitimate transactions only span `step` 1–7 while fraud extends to `step` 95, "
        "so real-world deployment requires validation on broader chronological data."
    )

elif page == "Predict Transaction":
    st.subheader("Predict Fraud Risk for a Transaction")
    st.write("Select a model, enter the pre-transaction details, and click **Predict Fraud Risk**.")

    model_names = list(models.keys())
    default_idx = (
        model_names.index("Random Forest")
        if "Random Forest" in model_names
        else 0
    )

    model_name = st.selectbox(
        "Prediction Model (Random Forest: threshold-tuned workflow)",
        model_names,
        index=default_idx,
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            tx_type = st.selectbox(
                "Transaction Type",
                ["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"],
            )
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=None,
                step=1000.0,
                placeholder="Enter amount (> 0)",
            )
            dest_type = st.selectbox(
                "Recipient Account Type",
                ["Customer / Non-Merchant (C)", "Merchant (M)"],
            )

        with col2:
            oldbalance_org = st.number_input(
                "Sender Old Balance",
                min_value=0.0,
                value=None,
                step=1000.0,
                placeholder="Enter sender balance",
            )
            oldbalance_dest = st.number_input(
                "Recipient Old Balance",
                min_value=0.0,
                value=None,
                step=1000.0,
                placeholder="Enter recipient balance (0 for M)",
            )

        with col3:
            threshold = st.slider(
                "Decision Threshold",
                min_value=0.05,
                max_value=0.95,
                value=MODEL_THRESHOLDS.get(model_name, DEFAULT_THRESHOLD),
                step=0.05,
                key=f"threshold_{model_name}",
            )
            st.caption(
                "Changing the threshold changes the classification decision, "
                "not the model's predicted probability. Thresholds other than "
                "the tuned Random Forest threshold are for experimentation."
            )

        st.caption(
            "Note: The 0.20 threshold was specifically tuned for Random Forest using the project's "
            "financial cost assumptions (0.50 is an unoptimised default for other models). "
            "In this dataset, Merchant (M) accounts only appear on PAYMENT transactions and their "
            "destination balances are unavailable (recorded as 0)."
        )

        submitted = st.form_submit_button(
            "🛡️ Predict Fraud Risk", type="primary", use_container_width=True
        )

    if submitted:
        if amount is None or amount <= 0:
            st.warning("Transaction amount must be greater than zero.")
            st.stop()

        if oldbalance_org is None:
            st.warning("Please enter the sender's old balance before predicting.")
            st.stop()

        is_merchant = 1 if dest_type.startswith("Merchant") else 0

        if (tx_type == "PAYMENT") != bool(is_merchant):
            st.warning(
                "This recipient type and transaction type combination was not represented "
                "in the training dataset (a dataset-specific restriction, not a universal banking rule)."
            )
            st.stop()

        if is_merchant:
            oldbalance_dest = 0.0
            st.caption(
                "Merchant destination balance set to 0.0 to match the dataset's recording convention "
                "(merchant balances are unavailable in this dataset, not necessarily zero in reality)."
            )
        elif oldbalance_dest is None:
            st.warning("Please enter the recipient's old balance before predicting.")
            st.stop()

        tx_df = pd.DataFrame([{
            "type": tx_type,
            "amount": amount,
            "oldbalanceOrg": oldbalance_org,
            "oldbalanceDest": oldbalance_dest,
            "is_merchant_dest": is_merchant,
        }])

        prediction, probability = get_prediction_frame(
            tx_df,
            models[model_name],
            metadata,
            model_name=model_name,
            threshold=threshold,
        )

        st.divider()
        if model_name != "Random Forest":
            st.info(
                f"Using {model_name} with threshold {threshold:.2f}. "
                "The 0.20 threshold was specifically tuned for Random Forest; "
                "0.50 is an unoptimised default for other models."
            )

        if prediction == 1:
            st.error(
                f"⚠️ **High fraud risk** — estimated probability: "
                f"**{probability:.1%}** (threshold: {threshold:.2f})"
            )
            st.warning(
                "Recommended action: place transaction on temporary hold for "
                "step-up authentication or manual fraud-analyst review."
            )
        else:
            st.success(
                f"✅ **Low fraud risk** — estimated probability: "
                f"**{probability:.1%}** (threshold: {threshold:.2f})"
            )

        engineered = add_features(tx_df)
        with st.expander("View engineered pre-transaction signals"):
            st.dataframe(engineered, use_container_width=True, hide_index=True)

        st.caption(f"Model used: {model_name}")

elif page == "Model Performance":
    st.subheader("Model Comparison (5-Fold Stratified CV on Training Split)")
    st.caption(
        f"Cross-validation is computed exclusively on the 80% training split "
        f"({test_data['train_size']:,} rows). The held-out 20% test set "
        f"({test_data['test_size']:,} rows) is evaluated once below."
    )

    display_results = results.copy()
    for col in ["Precision", "Recall", "F1", "ROC AUC", "PR-AUC"]:
        display_results[col] = display_results[col].map(lambda x: f"{x:.4f}")
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    st.markdown("### Best model by training CV PR-AUC")
    best_model = trained["best_model"]
    best_pr_auc = float(
        results.loc[results["Model"] == best_model, "PR-AUC"].iloc[0]
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Model", best_model)
    m2.metric("Training CV PR-AUC", f"{best_pr_auc:.4f}")
    m3.metric(
        f"Holdout Test Precision (t={test_data['threshold']:.2f})",
        f"{test_data['precision']:.4f}",
    )
    m4.metric(
        f"Holdout Test Recall (t={test_data['threshold']:.2f})",
        f"{test_data['recall']:.4f}",
    )
    st.caption(
        f"Holdout metrics are for {test_data['model']} "
        f"at threshold {test_data['threshold']:.2f}."
    )

    st.markdown("### Feature importance / coefficients (Deployment Models)")
    st.caption(
        "These explanations are computed from the deployment models refitted on all available "
        "data after holdout evaluation, rather than exclusively from the holdout set."
    )
    st.write(
        "- **Random Forest** and **Gradient Boosting** report non-negative **feature importance** scores.\n"
        "- **Logistic Regression** reports **signed coefficients**, where positive values increase predicted fraud log-odds "
        "and negative values decrease them."
    )
    selected = st.selectbox("Model", list(models.keys()), index=0)
    importance = get_feature_importance(
        models[selected], metadata["feature_names"]
    )

    if importance is not None:
        st.dataframe(importance.head(20), use_container_width=True, hide_index=True)

elif page == "Data Explorer":
    st.subheader("Data Explorer")

    tab1, tab2, tab3 = st.tabs(["Preview", "Summary", "Missing Values"])

    with tab1:
        st.dataframe(raw_df.head(100), use_container_width=True, hide_index=True)

    with tab2:
        st.dataframe(raw_df.describe(include="all").T, use_container_width=True)

    with tab3:
        missing = pd.DataFrame({
            "Missing Values": raw_df.isnull().sum(),
            "Percentage": (raw_df.isnull().mean() * 100).round(2),
        }).sort_values("Missing Values", ascending=False)
        st.dataframe(missing, use_container_width=True)