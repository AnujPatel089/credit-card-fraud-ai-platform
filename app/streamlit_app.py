<<<<<<< HEAD
import logging
import uuid

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from pydantic import ValidationError

from fraud_platform.features import build_input_frame
from fraud_platform.health import (
    HealthStatus,
    build_application_health,
)
from fraud_platform.inference import FraudInferenceService
from fraud_platform.logging_config import configure_logging, log_event
from fraud_platform.risk import classify_score, get_risk_level
from fraud_platform.settings import ApplicationSettings

settings = ApplicationSettings.from_environment()

configure_logging(level=settings.log_level)

logger = logging.getLogger(__name__)

=======
import os
import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Fraud Detection Platform",
    page_icon="💳",
<<<<<<< HEAD
    layout="wide",
)

log_event(
    logger,
    logging.INFO,
    "Streamlit application started",
    application=settings.application_name,
    shap_enabled=settings.enable_shap,
    analytics_enabled=settings.enable_analytics,
    simulation_enabled=settings.enable_simulation,
)


# =========================
# File Paths
# =========================

BASE_DIR = settings.base_dir

MODEL_PATH = settings.model_path
COLUMNS_PATH = settings.columns_path
THRESHOLD_PATH = settings.threshold_path
METADATA_PATH = settings.metadata_path
DATA_PATH = settings.dataset_path


# =========================
# Load Resources
# =========================


@st.cache_resource
def load_inference_service() -> FraudInferenceService:
    """Load trusted model artefacts once per Streamlit process."""

    log_event(
        logger,
        logging.INFO,
        "Initialising inference service",
    )

    return FraudInferenceService.from_files(
        model_path=MODEL_PATH,
        columns_path=COLUMNS_PATH,
        threshold_path=THRESHOLD_PATH,
        metadata_path=METADATA_PATH,
    )


try:
    inference_service = load_inference_service()

except Exception as error:
    log_event(
        logger,
        logging.CRITICAL,
        "Application startup failed",
        error_type=type(error).__name__,
    )

    st.error("The application could not load the required model artefacts.")
    st.exception(error)
    st.stop()


model = inference_service.model
best_threshold = inference_service.classification_threshold


@st.cache_resource
def load_explainer():
    """Create and cache the SHAP explainer."""

    log_event(
        logger,
        logging.INFO,
        "Initialising SHAP explainer",
    )

    return shap.TreeExplainer(model)


try:
    explainer = load_explainer() if settings.enable_shap else None

except Exception as error:
    log_event(
        logger,
        logging.ERROR,
        "SHAP explainer initialisation failed",
        error_type=type(error).__name__,
    )

    st.warning(
        "The model loaded successfully, but SHAP explainability "
        "is currently unavailable."
    )
    st.exception(error)
    explainer = None


if not settings.enable_shap:
    log_event(
        logger,
        logging.INFO,
        "SHAP explainability disabled by configuration",
    )


application_health = build_application_health(
    model_path=MODEL_PATH,
    columns_path=COLUMNS_PATH,
    threshold_path=THRESHOLD_PATH,
    metadata_path=METADATA_PATH,
    dataset_path=DATA_PATH,
    explainer=explainer,
)

log_event(
    logger,
    logging.INFO,
    "Application health evaluated",
    health_status=application_health.status.value,
    component_count=len(application_health.components),
)


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    """Load the analytics dataset once per Streamlit process."""

    return pd.read_csv(path)
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde


# =========================
# Sidebar
# =========================

st.sidebar.title("About")
<<<<<<< HEAD

st.sidebar.subheader("System Status")

if application_health.status == HealthStatus.HEALTHY:
    st.sidebar.success("All core components are operational.")

elif application_health.status == HealthStatus.DEGRADED:
    st.sidebar.warning("The application is operational with limited functionality.")

else:
    st.sidebar.error("One or more required components are unavailable.")

with st.sidebar.expander("View component health"):
    for component in application_health.components:
        display_name = component.component.replace(
            "_",
            " ",
        ).title()

        if component.status == HealthStatus.HEALTHY:
            icon = "✅"

        elif component.status == HealthStatus.DEGRADED:
            icon = "⚠️"

        else:
            icon = "❌"

        st.write(f"{icon} **{display_name}**")

        st.caption(component.message)

with st.sidebar.expander("Runtime Configuration"):
    st.write(f"**Application:** {settings.application_name}")

    st.write(f"**Log level:** {logging.getLevelName(settings.log_level)}")

    st.write(f"**SHAP enabled:** {settings.enable_shap}")

    st.write(f"**Analytics enabled:** {settings.enable_analytics}")

    st.write(f"**Simulation enabled:** {settings.enable_simulation}")

    st.caption("Runtime settings can be changed using environment variables.")

st.sidebar.info(
    """
    AI-powered fraud detection dashboard using machine learning,
    threshold optimisation, SHAP explainability, and risk scoring.
    """
)

st.sidebar.metric(
    "Decision Threshold",
    f"{best_threshold:.2f}",
)

st.sidebar.warning(
    "Demonstration prototype only. Do not use this application "
    "to make automated financial decisions."
)

=======
st.sidebar.info(
    """
    AI-powered fraud detection dashboard using machine learning,
    threshold optimization, SHAP explainability, and risk scoring.
    """
)

st.sidebar.metric("Decision Threshold", f"{best_threshold:.2f}")
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

# =========================
# Main UI
# =========================

st.title("💳 Credit Card Fraud Detection Platform")

<<<<<<< HEAD
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Fraud Prediction",
        "Fraud Analytics",
        "Model Info",
        "Live Simulation",
    ]
)


# =========================
# Tab 1: Fraud Prediction
# =========================

with tab1:
    st.write(
        "Enter transaction details to calculate the model score "
        "and estimated risk level."
    )
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

    col1, col2 = st.columns(2)

    with col1:
<<<<<<< HEAD
        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            max_value=10000.0,
            value=250.0,
        )

        transaction_hour = st.slider(
            "Transaction Hour",
            min_value=0,
            max_value=23,
            value=12,
        )

        foreign_transaction = st.selectbox(
            "Foreign Transaction",
            options=[0, 1],
        )

        location_mismatch = st.selectbox(
            "Location Mismatch",
            options=[0, 1],
        )

    with col2:
        device_trust_score = st.slider(
            "Device Trust Score",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
        )

        velocity_last_24h = st.slider(
            "Transactions in Last 24 Hours",
            min_value=0,
            max_value=20,
            value=3,
        )

        cardholder_age = st.slider(
            "Cardholder Age",
            min_value=18,
            max_value=90,
            value=35,
        )

        merchant_category = st.selectbox(
            "Merchant Category",
            options=[
                "retail",
                "travel",
                "online",
                "grocery",
                "entertainment",
            ],
        )

    if st.button(
        "Analyze Transaction",
        type="primary",
    ):
        request_id = uuid.uuid4().hex

        raw_transaction = {
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
            "amount": amount,
            "transaction_hour": transaction_hour,
            "foreign_transaction": foreign_transaction,
            "location_mismatch": location_mismatch,
            "device_trust_score": device_trust_score,
            "velocity_last_24h": velocity_last_24h,
            "cardholder_age": cardholder_age,
            "merchant_category": merchant_category,
<<<<<<< HEAD
        }

        try:
            log_event(
                logger,
                logging.INFO,
                "Prediction request received",
                request_id=request_id,
            )

            result = inference_service.predict_transaction(raw_transaction)

            fraud_probability = result.model_score
            prediction = result.prediction
            risk_level = result.risk_level
            risk_score = result.risk_score

        except ValidationError as error:
            log_event(
                logger,
                logging.WARNING,
                "Transaction validation failed",
                request_id=request_id,
                error_count=len(error.errors()),
            )

            st.error("Please correct the invalid transaction information.")

            for validation_error in error.errors():
                field_name = ".".join(str(part) for part in validation_error["loc"])

                st.warning(f"{field_name}: {validation_error['msg']}")

        except Exception as error:
            log_event(
                logger,
                logging.ERROR,
                "Transaction prediction failed",
                request_id=request_id,
                error_type=type(error).__name__,
            )

            st.error(
                "The transaction could not be analysed because "
                "of an unexpected application error."
            )
            st.exception(error)

        else:
            log_event(
                logger,
                logging.INFO,
                "Prediction result displayed",
                request_id=request_id,
                prediction=prediction,
                risk_level=risk_level,
            )

            st.subheader("Fraud Analysis Result")

            result_col1, result_col2, result_col3 = st.columns(3)

            result_col1.metric(
                "Model Score",
                f"{fraud_probability:.2%}",
            )

            result_col2.metric(
                "Risk Level",
                risk_level,
            )

            result_col3.metric(
                "Rule-Based Risk Score",
                risk_score,
            )

            if prediction == 1:
                st.error("⚠️ The model identified elevated transaction risk.")

                st.warning(
                    "Decision support: route the transaction "
                    "for manual review or apply additional verification."
                )

            else:
                st.success("The model identified lower transaction risk.")

                st.info(
                    "Decision support: continue using standard "
                    "verification and fraud-control procedures."
                )

            st.caption(
                "This project is a demonstration prototype and is "
                "not validated for real financial decisions."
            )

            # =========================
            # SHAP Explanation
            # =========================

            st.subheader("Model Explanation")

            st.caption(
                "SHAP explains how features influenced this model "
                "output. It does not establish causation."
            )

            if explainer is None:
                st.warning("SHAP explainability is unavailable for this session.")

            else:
                try:
                    input_data = build_input_frame(raw_transaction)

                    input_encoded = inference_service.prepare_model_input(input_data)

                    shap_values = explainer.shap_values(input_encoded)

                    fig, _ = plt.subplots()

                    if isinstance(shap_values, list):
                        shap.summary_plot(
                            shap_values[1],
                            input_encoded,
                            plot_type="bar",
                            show=False,
                        )

                    elif len(shap_values.shape) == 3:
                        shap.summary_plot(
                            shap_values[:, :, 1],
                            input_encoded,
                            plot_type="bar",
                            show=False,
                        )

                    else:
                        shap.summary_plot(
                            shap_values,
                            input_encoded,
                            plot_type="bar",
                            show=False,
                        )

                    st.pyplot(fig)
                    plt.close(fig)

                    log_event(
                        logger,
                        logging.INFO,
                        "SHAP explanation generated",
                        request_id=request_id,
                    )

                except Exception as error:
                    log_event(
                        logger,
                        logging.ERROR,
                        "SHAP explanation failed",
                        request_id=request_id,
                        error_type=type(error).__name__,
                    )

                    st.warning(
                        "The prediction was completed, but the "
                        "SHAP explanation could not be generated."
                    )
                    st.exception(error)


# =========================
# Tab 2: Fraud Analytics
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
# =========================

with tab2:
    st.subheader("Fraud Analytics Dashboard")

<<<<<<< HEAD
    if not settings.enable_analytics:
        st.info("Analytics are disabled by application configuration.")

    else:
        try:
            df = load_dataset(str(DATA_PATH))

        except Exception as error:
            log_event(
                logger,
                logging.ERROR,
                "Analytics dataset loading failed",
                error_type=type(error).__name__,
                dataset_file=DATA_PATH.name,
            )

            st.error("The analytics dataset could not be loaded.")
            st.exception(error)

        else:
            log_event(
                logger,
                logging.INFO,
                "Analytics dataset loaded",
                row_count=len(df),
                column_count=len(df.columns),
            )

            required_columns = {
                "is_fraud",
                "amount",
                "transaction_hour",
                "merchant_category",
            }

            missing_columns = required_columns.difference(df.columns)

            if missing_columns:
                log_event(
                    logger,
                    logging.ERROR,
                    "Analytics dataset schema validation failed",
                    missing_column_count=len(missing_columns),
                )

                st.error(
                    "The analytics dataset is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )

            else:
                total_transactions = len(df)
                fraud_count = int(df["is_fraud"].sum())
                fraud_rate = float(df["is_fraud"].mean())

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    total_transactions,
                )

                col2.metric(
                    "Fraud Cases",
                    fraud_count,
                )

                col3.metric(
                    "Fraud Rate",
                    f"{fraud_rate:.2%}",
                )

                st.subheader("Fraud Distribution")

                st.bar_chart(df["is_fraud"].value_counts())

                st.subheader("Average Amount by Fraud Status")

                st.bar_chart(df.groupby("is_fraud")["amount"].mean())

                st.subheader("Fraud Rate by Transaction Hour")

                st.line_chart(df.groupby("transaction_hour")["is_fraud"].mean())

                st.subheader("Fraud Rate by Merchant Category")

                st.bar_chart(df.groupby("merchant_category")["is_fraud"].mean())


# =========================
# Tab 3: Model Information
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
# =========================

with tab3:
    st.subheader("Model Information")

<<<<<<< HEAD
    st.subheader("Operational Health")

    health_col1, health_col2 = st.columns(2)

    health_col1.metric(
        "Overall Status",
        application_health.status.value.title(),
    )

    healthy_components = sum(
        component.status == HealthStatus.HEALTHY
        for component in application_health.components
    )

    health_col2.metric(
        "Healthy Components",
        (f"{healthy_components}/{len(application_health.components)}"),
    )

    for component in application_health.components:
        display_name = component.component.replace(
            "_",
            " ",
        ).title()

        if component.status == HealthStatus.HEALTHY:
            st.success(f"{display_name}: {component.message}")

        elif component.status == HealthStatus.DEGRADED:
            st.warning(f"{display_name}: {component.message}")

        else:
            st.error(f"{display_name}: {component.message}")

    st.write(
        """
        This fraud detection platform uses a Random Forest
        machine-learning model.

        The current prototype includes:

        - Feature engineering
        - Rule-based risk scoring
        - Threshold-based classification
        - Fraud model scoring
        - SHAP explainability
        - Decision-support recommendations
        """
    )

    st.subheader("Risk Levels")

    st.write(
        """
        - Low Risk: score below 30%
        - Medium Risk: score from 30% to below 60%
        - High Risk: score from 60% to below 85%
        - Critical Risk: score of 85% or above
        """
    )

    st.subheader("Responsible Use")

    st.warning(
        "This application is a demonstration prototype. "
        "It must not independently approve, decline, or block transactions."
    )

    st.write(
        """
        Human oversight is required.

        False positives may incorrectly flag legitimate customers.
        False negatives may allow fraudulent transactions to pass.

        The displayed score should not be treated as a calibrated
        real-world fraud probability unless calibration has been
        independently evaluated and documented.
        """
    )

=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

# =========================
# Tab 4: Live Simulation
# =========================

with tab4:
    st.subheader("Live Transaction Simulation")

<<<<<<< HEAD
    if not settings.enable_simulation:
        st.info("Live simulation is disabled by application configuration.")

    else:
        try:
            simulation_df = load_dataset(str(DATA_PATH))

        except Exception as error:
            log_event(
                logger,
                logging.ERROR,
                "Simulation dataset loading failed",
                error_type=type(error).__name__,
                dataset_file=DATA_PATH.name,
            )

            st.error("The simulation dataset could not be loaded.")
            st.exception(error)

        else:
            if simulation_df.empty:
                st.warning("The simulation dataset contains no transactions.")

            elif "is_fraud" not in simulation_df.columns:
                st.error("The simulation dataset is missing the is_fraud column.")

            else:
                max_sample_size = min(
                    100,
                    len(simulation_df),
                )

                min_sample_size = min(
                    5,
                    max_sample_size,
                )

                default_sample_size = min(
                    10,
                    max_sample_size,
                )

                sample_size = st.slider(
                    "Number of transactions to simulate",
                    min_value=min_sample_size,
                    max_value=max_sample_size,
                    value=default_sample_size,
                )

                if st.button("Run Simulation"):
                    simulation_id = uuid.uuid4().hex

                    try:
                        log_event(
                            logger,
                            logging.INFO,
                            "Simulation started",
                            simulation_id=simulation_id,
                            sample_size=sample_size,
                        )

                        simulated = simulation_df.sample(
                            sample_size,
                            random_state=42,
                        ).copy()

                        simulation_features = simulated.drop(columns=["is_fraud"])

                        probabilities = inference_service.predict_probabilities(
                            simulation_features
                        )

                        simulated["fraud_probability"] = probabilities

                        simulated["risk_level"] = simulated["fraud_probability"].apply(
                            get_risk_level
                        )

                        simulated["model_prediction"] = simulated[
                            "fraud_probability"
                        ].apply(
                            lambda score: classify_score(
                                score,
                                best_threshold,
                            )
                        )

                        display_columns = [
                            "amount",
                            "transaction_hour",
                            "merchant_category",
                            "fraud_probability",
                            "risk_level",
                            "model_prediction",
                            "is_fraud",
                        ]

                        st.dataframe(
                            simulated[display_columns],
                            use_container_width=True,
                        )

                        flagged_count = int(simulated["model_prediction"].sum())

                        st.metric(
                            "Flagged Transactions",
                            flagged_count,
                        )

                        log_event(
                            logger,
                            logging.INFO,
                            "Simulation completed",
                            simulation_id=simulation_id,
                            sample_size=sample_size,
                            flagged_count=flagged_count,
                        )

                    except Exception as error:
                        log_event(
                            logger,
                            logging.ERROR,
                            "Simulation failed",
                            simulation_id=simulation_id,
                            error_type=type(error).__name__,
                        )

                        st.error("The transaction simulation failed.")
                        st.exception(error)
=======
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
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
