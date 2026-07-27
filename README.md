# 💳 Credit Card Fraud Detection Platform

<<<<<<< HEAD
An end-to-end machine-learning platform for credit card fraud detection, risk scoring, explainability, analytics, simulation, model integrity validation, and operational health monitoring.

## Project Overview

This project demonstrates how a machine-learning fraud detection system can be structured as a reliable and maintainable application.

The platform accepts transaction information, validates the input, generates engineered fraud-risk features, calculates a rule-based risk score, produces a model score, applies a configurable decision threshold, and explains the result using SHAP.

The application includes:

* Fraud prediction engine
* Input validation with Pydantic
* Feature engineering
* Rule-based risk scoring
* Configurable classification threshold
* SHAP explainability
* Fraud analytics dashboard
* Live transaction simulation
* Structured JSON logging
* Model artefact integrity validation
* Application health checks
* Environment-based configuration
* Streamlit user interface
* Automated tests
* Docker support
=======
## Project Overview

This project is an AI-powered fraud detection and risk analytics platform that predicts whether a credit card transaction is fraudulent using machine learning.

The platform includes:
- Fraud prediction engine
- Risk scoring system
- Threshold optimization
- SHAP explainability
- Fraud analytics dashboard
- Live transaction simulation
- Streamlit deployment
- Docker support
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

---

## Business Problem

<<<<<<< HEAD
Financial institutions must detect suspicious transactions quickly while limiting unnecessary disruption for legitimate customers.

A fraud detection system must balance two important risks:

* **False positives:** legitimate transactions incorrectly flagged as fraud
* **False negatives:** fraudulent transactions incorrectly classified as legitimate

This platform demonstrates how machine learning can support fraud analysts by:

* Identifying elevated-risk transactions
* Prioritising transactions for manual review
* Supporting fraud investigation workflows
* Reducing potential financial losses
* Improving visibility into fraud patterns
* Providing explainable decision support

This project is a demonstration prototype and must not be used as the sole basis for approving, declining, or blocking real financial transactions.
=======
Financial institutions must detect fraudulent transactions quickly while minimizing false positives.

This platform helps:
- Detect suspicious transactions
- Reduce fraud losses
- Support fraud investigation teams
- Improve financial security
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde

---

## Dataset

<<<<<<< HEAD
The project uses a custom fraud dataset containing approximately:

* 10,000 transactions
* Transaction amounts
* Transaction hours
* Merchant categories
* Device trust scores
* Foreign transaction indicators
* Location mismatch indicators
* Transaction velocity information
* Cardholder ages
* Fraud labels

The target variable is:

```python
is_fraud
```

Target values:

```text
0 = legitimate transaction
1 = fraudulent transaction
```

Default dataset location:

```text
data/raw/credit_card_fraud_10k.csv
```

---

## Machine-Learning Workflow

The platform follows this general workflow:

```text
Raw transaction
      ↓
Pydantic validation
      ↓
Feature engineering
      ↓
Rule-based risk scoring
      ↓
Categorical encoding
      ↓
Model-column alignment
      ↓
Random Forest prediction
      ↓
Threshold-based classification
      ↓
Risk-level assignment
      ↓
SHAP explanation
```

---

## Model

The current platform uses a:

```text
RandomForestClassifier
```

The model returns a positive-class score for each transaction.

A stored classification threshold is then used to convert the score into a binary prediction:

```python
prediction = int(model_score >= classification_threshold)
```

The current threshold is loaded from:

```text
models/best_threshold.pkl
```

The displayed model score should not automatically be interpreted as a calibrated real-world probability unless probability calibration has been independently evaluated.

---

## Risk Levels

The application maps model scores to the following risk levels:

| Model score      | Risk level    |
| ---------------- | ------------- |
| Below 30%        | Low Risk      |
| 30% to below 60% | Medium Risk   |
| 60% to below 85% | High Risk     |
| 85% and above    | Critical Risk |

The model classification threshold and the displayed risk level serve different purposes.

* The classification threshold determines the binary model prediction.
* The risk-level boundaries provide an interpretable risk category.

---

## Rule-Based Risk Score

In addition to the machine-learning model, the platform calculates a rule-based risk score using suspicious transaction indicators such as:

* High transaction amount
* Night-time transaction
* Foreign transaction
* Location mismatch
* High transaction velocity
* Low device trust score

The rule-based score provides additional context but does not replace the machine-learning model.

---

## Input Validation

Transaction inputs are validated before feature engineering or model inference.

Validation includes:

* Required-field checks
* Numeric range validation
* Finite-number validation
* Merchant-category validation
* Rejection of unexpected fields
* Whitespace normalisation
* Binary indicator validation

Invalid transactions are rejected before reaching the model.

---

## Model Artefact Integrity

The platform validates model artefacts before loading them.

Protected artefacts include:

```text
models/fraud_model.pkl
models/model_columns.pkl
models/best_threshold.pkl
models/metadata.json
```

The metadata file stores:

* Model version
* Expected artefact filenames
* SHA-256 checksum for the model
* SHA-256 checksum for model columns
* SHA-256 checksum for the threshold

The application refuses to load artefacts when:

* A required file is missing
* A filename does not match metadata
* A checksum does not match
* Metadata contains invalid JSON
* Required metadata fields are missing

Generate metadata with:

```powershell
python -m scripts.generate_model_metadata
```

---

## Application Health Checks

The platform evaluates the operational health of:

* Fraud model
* Model-column artefact
* Classification threshold
* Model metadata
* Analytics dataset
* SHAP explainer

Possible overall states:

```text
healthy
degraded
unhealthy
```

A degraded state means core prediction can still operate, but an optional feature such as SHAP or analytics may be unavailable.

An unhealthy state means a required prediction component is unavailable.

Health information is displayed in:

* The Streamlit sidebar
* The Model Info tab
* Structured application logs

---

## Structured Logging

The application produces one-line JSON logs.

Example:

```json
{
  "timestamp": "2026-07-27T20:31:02.219579+00:00",
  "level": "INFO",
  "logger": "__main__",
  "message": "Streamlit application started",
  "application": "credit-card-fraud-ai-platform"
}
```

Logged events include:

* Application startup
* Model artefact validation
* Model loading
* Health evaluation
* Prediction requests
* Prediction completion
* Validation failures
* SHAP generation
* Analytics loading
* Simulation execution

Privacy-sensitive transaction values are not written to logs.

---

## Environment Configuration

Runtime settings can be controlled using environment variables or a local `.env` file.

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Supported variables:

```text
FRAUD_APPLICATION_NAME
FRAUD_LOG_LEVEL

FRAUD_MODEL_DIR
FRAUD_MODEL_FILE
FRAUD_COLUMNS_FILE
FRAUD_THRESHOLD_FILE
FRAUD_METADATA_FILE

FRAUD_DATASET_PATH

FRAUD_ENABLE_SHAP
FRAUD_ENABLE_ANALYTICS
FRAUD_ENABLE_SIMULATION
```

Example:

```env
FRAUD_APPLICATION_NAME=credit-card-fraud-ai-platform
FRAUD_LOG_LEVEL=INFO

FRAUD_MODEL_DIR=models
FRAUD_MODEL_FILE=fraud_model.pkl
FRAUD_COLUMNS_FILE=model_columns.pkl
FRAUD_THRESHOLD_FILE=best_threshold.pkl
FRAUD_METADATA_FILE=metadata.json

FRAUD_DATASET_PATH=data/raw/credit_card_fraud_10k.csv

FRAUD_ENABLE_SHAP=true
FRAUD_ENABLE_ANALYTICS=true
FRAUD_ENABLE_SIMULATION=true
```

Configuration priority:

```text
Operating-system environment variable
      ↓
.env file
      ↓
Application default
```

The local `.env` file must not be committed.

---

## Project Structure

```text
credit-card-fraud-ai-platform/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── raw/
│       └── credit_card_fraud_10k.csv
│
├── fraud_platform/
│   ├── __init__.py
│   ├── artifacts.py
│   ├── config.py
│   ├── features.py
│   ├── health.py
│   ├── inference.py
│   ├── logging_config.py
│   ├── risk.py
│   ├── schemas.py
│   └── settings.py
│
├── models/
│   ├── best_threshold.pkl
│   ├── fraud_model.pkl
│   ├── metadata.json
│   └── model_columns.pkl
│
├── scripts/
│   ├── __init__.py
│   └── generate_model_metadata.py
│
├── tests/
│   ├── test_artifacts.py
│   ├── test_features.py
│   ├── test_health.py
│   ├── test_inference.py
│   ├── test_logging_config.py
│   ├── test_package.py
│   ├── test_risk.py
│   ├── test_schemas.py
│   └── test_settings.py
│
├── .env.example
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── requirements-lock.txt
└── README.md
```

---

## Installation

### Requirements

* Python 3.12
* pip
* Git

Clone the repository:

```powershell
git clone https://github.com/AnujPatel089/credit-card-fraud-ai-platform.git
cd credit-card-fraud-ai-platform
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Upgrade packaging tools:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

Install the project with development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

Verify the package:

```powershell
python -c "import fraud_platform; print(fraud_platform.__file__)"
```

---

## Run the Streamlit Application

Start the application from the repository root:

```powershell
python -m streamlit run app\streamlit_app.py
```

Streamlit will display a local URL, usually:

```text
http://localhost:8501
```

Clear the Streamlit cache when model artefacts or settings change:

```powershell
python -m streamlit cache clear
```

---

## Application Tabs

### Fraud Prediction

Allows users to enter transaction details and receive:

* Model score
* Binary prediction
* Risk level
* Rule-based risk score
* Decision-support guidance
* SHAP feature explanation

### Fraud Analytics

Displays:

* Total transaction count
* Fraud-case count
* Fraud rate
* Fraud distribution
* Average amount by fraud status
* Fraud rate by transaction hour
* Fraud rate by merchant category

### Model Info

Displays:

* Operational health
* Healthy component count
* Model information
* Risk-level definitions
* Responsible-use guidance

### Live Simulation

Allows users to sample transactions from the dataset and view:

* Model scores
* Risk levels
* Binary predictions
* Ground-truth fraud labels
* Number of flagged transactions

---

## Running Tests

Run the full test suite:

```powershell
python -m pytest -v
```

The project currently includes tests for:

* Artefact integrity
* SHA-256 generation
* Feature engineering
* Health checks
* Inference behaviour
* Model-column alignment
* Structured logging
* Risk-level boundaries
* Input validation
* Environment settings
* `.env` loading
* Package imports

Run a specific file:

```powershell
python -m pytest tests\test_inference.py -v
```

Run coverage:

```powershell
python -m pytest --cov=fraud_platform --cov-report=term-missing
```

---

## Dependency Management

Direct project dependencies are maintained in:

```text
pyproject.toml
```

The exact local environment snapshot is stored in:

```text
requirements-lock.txt
```

Install direct and development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

Install from the exact environment snapshot:

```powershell
python -m pip install -r requirements-lock.txt
```

---

## Docker

Build the Docker image:

```powershell
docker build -t credit-card-fraud-ai-platform .
```

Run the container:

```powershell
docker run -p 8501:8501 credit-card-fraud-ai-platform
```

Open:

```text
http://localhost:8501
```

---

## Responsible AI and Limitations

This application is an educational and portfolio demonstration.

It is not validated for production financial decision-making.

Important limitations include:

* The dataset may not represent real banking traffic.
* Fraud patterns may change over time.
* The model may produce false positives.
* The model may produce false negatives.
* SHAP explanations describe model behaviour, not causation.
* The model score may not be probability-calibrated.
* Model performance may differ across customer groups.
* Human review is required for consequential decisions.
* Real deployment would require security, privacy, monitoring, retraining, governance, and regulatory controls.

The platform must not independently:

* Approve a transaction
* Decline a transaction
* Block a customer
* Restrict an account
* Make a legal or financial determination

---

## Future Improvements

Potential improvements include:

* FastAPI prediction service
* Authentication and role-based access
* Database-backed prediction history
* Model drift monitoring
* Data drift monitoring
* Probability calibration
* Fairness evaluation
* Model registry integration
* MLflow experiment tracking
* CI/CD with GitHub Actions
* Security scanning
* Container health checks
* Production observability
* Automated model retraining
* Cloud deployment
* Feature store integration

---

## Author

**Anuj Patel**

GitHub:

```text
https://github.com/AnujPatel089
```

Repository:

```text
https://github.com/AnujPatel089/credit-card-fraud-ai-platform
```

---

## Licence

This project is intended for educational, demonstration, and portfolio use.

Add a formal `LICENSE` file before redistributing or using the project commercially.
=======
Custom fraud dataset with:
- 10,000 transactions
- Fraud indicators
- Transaction amount
- Device trust score
- Foreign transaction flags
- Velocity-based fraud signals

Target variable:

```python
is_fraud
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
