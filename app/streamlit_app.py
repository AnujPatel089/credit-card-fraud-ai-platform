import os
import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Fraud Detection Platform",
    page_icon="💳",
    layout="wide"
)

# =========================
# Load Files
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
columns_path = os.path.join(BASE_DIR, "models", "model_columns.pkl")
threshold_path = os.path.join(BASE_DIR, "models", "best_threshold.pkl")
data_path = os.path.join(BASE_DIR, "data", "raw", "credit_card_fraud_10k.csv")

model = joblib.load(model_path)
model_columns = joblib.load(columns_path)
best_threshold = joblib.load(threshold_path)

explainer = shap.TreeExplainer(model)

# =========================
# Helper Function
# =========================

def get_risk_level(probability):
    if probability < 0.30:
        return "Low Risk"
    elif probability < 0.60:
        return "Medium Risk"
    elif probability < 0.85:
        return "High Risk"
    else:
        return "Critical Risk"


def prepare_input(input_data):
    input_encoded = pd.get_dummies(input_data, drop_first=True)

    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    return input_encoded


# =========================
# Sidebar
# =========================

st.sidebar.title("About")
st.sidebar.info(
    """
    AI-powered fraud detection dashboard using machine learning,
    threshold optimization, SHAP explainability, and risk scoring.
    """
)

st.sidebar.metric("Decision Threshold", f"{best_threshold:.2f}")

# =========================
# Main UI
# =========================

st.title("💳 Credit Card Fraud Detection Platform")

tab1, tab2, tab3, tab4 = st.tabs([
    "Fraud Prediction",
    "Fraud Analytics",
    "Model Info",
    "Live Simulation"
])

# =========================
# Tab 1: Prediction
# =========================

with tab1:
    st.write("Enter transaction details to calculate fraud probability and risk level.")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Transaction Amount", 0.0, 10000.0, 250.0)
        transaction_hour = st.slider("Transaction Hour", 0, 23, 12)
        foreign_transaction = st.selectbox("Foreign Transaction", [0, 1])
        location_mismatch = st.selectbox("Location Mismatch", [0, 1])

    with col2:
        device_trust_score = st.slider("Device Trust Score", 0.0, 1.0, 0.5)
        velocity_last_24h = st.slider("Transactions in Last 24h", 0, 20, 3)
        cardholder_age = st.slider("Cardholder Age", 18, 90, 35)
        merchant_category = st.selectbox(
            "Merchant Category",
            ["retail", "travel", "online", "grocery", "entertainment"]
        )

    if st.button("Analyze Transaction"):

        high_amount_flag = int(amount > 200)
        night_transaction = int(0 <= transaction_hour <= 5)
        high_velocity_flag = int(velocity_last_24h > 5)
        low_trust_device = int(device_trust_score < 0.3)

        risk_score = (
            foreign_transaction * 2
            + location_mismatch * 2
            + high_velocity_flag * 2
            + night_transaction
            + low_trust_device * 2
        )

        input_data = pd.DataFrame([{
            "amount": amount,
            "transaction_hour": transaction_hour,
            "foreign_transaction": foreign_transaction,
            "location_mismatch": location_mismatch,
            "device_trust_score": device_trust_score,
            "velocity_last_24h": velocity_last_24h,
            "cardholder_age": cardholder_age,
            "merchant_category": merchant_category,
            "high_amount_flag": high_amount_flag,
            "night_transaction": night_transaction,
            "high_velocity_flag": high_velocity_flag,
            "low_trust_device": low_trust_device,
            "risk_score": risk_score
        }])

        input_encoded = prepare_input(input_data)

        fraud_probability = model.predict_proba(input_encoded)[0][1]
        prediction = int(fraud_probability >= best_threshold)
        risk_level = get_risk_level(fraud_probability)

        st.subheader("Fraud Analysis Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric("Fraud Probability", f"{fraud_probability:.2%}")
        result_col2.metric("Risk Level", risk_level)
        result_col3.metric("Risk Score", risk_score)

        if prediction == 1:
            st.error("⚠️ Transaction flagged as potentially fraudulent.")
            st.warning("Recommended Action: Block transaction or request additional verification.")
        else:
            st.success("✅ Transaction appears legitimate.")
            st.info("Recommended Action: Approve transaction.")

        # =========================
        # SHAP Explanation
        # =========================

        st.subheader("Why This Transaction Was Flagged")

        shap_values = explainer.shap_values(input_encoded)

        fig, ax = plt.subplots()

        if isinstance(shap_values, list):
            shap.summary_plot(
                shap_values[1],
                input_encoded,
                plot_type="bar",
                show=False
            )
        elif len(shap_values.shape) == 3:
            shap.summary_plot(
                shap_values[:, :, 1],
                input_encoded,
                plot_type="bar",
                show=False
            )
        else:
            shap.summary_plot(
                shap_values,
                input_encoded,
                plot_type="bar",
                show=False
            )

        st.pyplot(fig)
        plt.clf()

# =========================
# Tab 2: Analytics
# =========================

with tab2:
    st.subheader("Fraud Analytics Dashboard")

    df = pd.read_csv(data_path)

    total_transactions = len(df)
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = df["is_fraud"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total_transactions)
    col2.metric("Fraud Cases", fraud_count)
    col3.metric("Fraud Rate", f"{fraud_rate:.2%}")

    st.subheader("Fraud Distribution")
    st.bar_chart(df["is_fraud"].value_counts())

    st.subheader("Average Amount by Fraud Status")
    st.bar_chart(df.groupby("is_fraud")["amount"].mean())

    st.subheader("Fraud Rate by Transaction Hour")
    st.line_chart(df.groupby("transaction_hour")["is_fraud"].mean())

    st.subheader("Fraud Rate by Merchant Category")
    st.bar_chart(df.groupby("merchant_category")["is_fraud"].mean())

# =========================
# Tab 3: Model Info
# =========================

with tab3:
    st.subheader("Model Information")

    st.write("""
    This fraud detection platform uses a Random Forest machine learning model.

    The system includes:
    - Feature engineering
    - Risk scoring
    - Threshold optimization
    - Fraud probability prediction
    - SHAP explainability
    - Business recommendation logic
    """)

    st.subheader("Risk Levels")

    st.write("""
    - Low Risk: Probability below 30%
    - Medium Risk: 30% to 60%
    - High Risk: 60% to 85%
    - Critical Risk: Above 85%
    """)

    st.subheader("Business Use Case")

    st.write("""
    This system can help financial institutions flag suspicious transactions
    before approval and reduce fraud-related losses.
    """)

# =========================
# Tab 4: Live Simulation
# =========================

with tab4:
    st.subheader("Live Transaction Simulation")

    df = pd.read_csv(data_path)

    sample_size = st.slider(
        "Number of transactions to simulate",
        5,
        100,
        10
    )

    if st.button("Run Simulation"):

        simulated = df.sample(sample_size, random_state=42).copy()

        X_sim = simulated.drop("is_fraud", axis=1)

        X_sim = pd.get_dummies(X_sim, drop_first=True)

        X_sim = X_sim.reindex(
            columns=model_columns,
            fill_value=0
        )

        probs = model.predict_proba(X_sim)[:, 1]

        simulated["fraud_probability"] = probs
        simulated["risk_level"] = simulated["fraud_probability"].apply(
            get_risk_level
        )

        simulated["model_prediction"] = (
            simulated["fraud_probability"] >= best_threshold
        ).astype(int)

        st.dataframe(
            simulated[
                [
                    "amount",
                    "transaction_hour",
                    "merchant_category",
                    "fraud_probability",
                    "risk_level",
                    "model_prediction",
                    "is_fraud"
                ]
            ]
        )

        flagged_count = simulated["model_prediction"].sum()

        st.metric(
            "Flagged Transactions",
            int(flagged_count)
        )