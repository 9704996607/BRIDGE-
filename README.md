
# 🌉 BridgeGuard ML – Bridge Condition Prediction System

## Project Overview

BridgeGuard ML is an end-to-end MLOps project designed to predict bridge conditions using machine learning and structural parameters.

The system integrates data preprocessing, feature engineering, model training, hyperparameter optimisation, experiment tracking, data versioning, automated testing, drift monitoring and containerised deployment.

## Objectives

- Predict bridge conditions using machine learning.
- Compare multiple classification algorithms.
- Optimise model hyperparameters.
- Track experiments using MLflow.
- Maintain reproducible pipelines using DVC.
- Detect data distribution changes.
- Automate testing and Docker builds using GitHub Actions.
- Deploy an interactive Streamlit dashboard.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine learning |
| Optuna | Hyperparameter optimisation |
| MLflow | Experiment tracking |
| DVC | Data versioning and pipeline management |
| Streamlit | Interactive dashboard |
| Docker | Containerisation |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |
| Git and GitHub | Version control |

## Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- Gaussian Naive Bayes

## Selected Model Performance

The deployed dashboard identifies Random Forest (Balanced)
as the selected model.

| Evaluation Metric | Score |
|---|---:|
| Cross-validation ROC-AUC | 0.9125 |
| Test ROC-AUC | 0.9348 |
| Test F1-Score | 0.6897 |
| Decision Threshold | 0.24 |

## Project Structure

    MLOPS/
    ├── .dvc/
    ├── .github/
    │   └── workflows/
    │       └── main.yaml
    ├── data/
    │   ├── raw/
    │   ├── ingested/
    │   └── monitoring/
    ├── models/
    ├── reports/
    ├── src/
    │   ├── data_ingestion.py
    │   ├── data_preprocessing.py
    │   ├── feature_engineering.py
    │   ├── model_building.py
    │   ├── model_evaluation.py
    │   └── monitor_drift.py
    ├── tests/
    │   ├── test_data.py
    │   ├── test_model.py
    │   └── test_monitoring.py
    ├── app.py
    ├── bridge_hpt.py
    ├── bridge_data.csv
    ├── Dockerfile
    ├── .dockerignore
    ├── .gitignore
    ├── dvc.yaml
    ├── dvc.lock
    ├── params.yaml
    ├── pytest.ini
    ├── requirements.txt
    └── README.md

## MLOps Pipeline

```mermaid
flowchart TD
    A[Bridge Dataset] --> B[Data Ingestion]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Model Training]
    E --> F[Model Evaluation]
    F --> G[Streamlit Dashboard]
    G --> H[Docker Deployment]
    G --> I[Inference Logging]
    I --> J[Data Drift Monitoring]
    E -.-> K[MLflow Experiment Tracking]
    L[DVC Pipeline] -.-> B
    M[GitHub Actions] --> N[Pipeline Reproduction]
    N --> O[Automated Testing]
    O --> P[Docker Build]
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/9704996607/BRIDGE-.git
cd BRIDGE-
```

Create a Python virtual environment:

```bash
python -m venv myenv
```

Activate the environment on Windows:

```cmd
myenv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install dvc pytest
```

## DVC Pipeline

Reproduce the machine learning pipeline:

```bash
dvc repro
```

Check pipeline status:

```bash
dvc status
```

Visualise pipeline architecture:

```bash
dvc dag
```

The local DVC pipeline has been verified.
Remote DVC storage is not currently configured.

## Hyperparameter Optimisation

```bash
python bridge_hpt.py
```

## MLflow Experiment Tracking

Start the MLflow dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Visit:

http://localhost:5000

MLflow records experiment parameters, metrics and
hyperparameter trials.

## Streamlit Application

```bash
streamlit run app.py
```

Visit:

http://localhost:8501

The application accepts:

- Age of bridge
- Traffic volume
- Material type
- Maintenance level

It displays predicted bridge condition, model scores
and demonstration maintenance recommendations.

## Docker Deployment

Build the Docker image:

```bash
docker build -t bridge-condition-app-v2:latest .
```

Run the container:

```bash
docker run -d -p 8501:8501 --name bridge-app bridge-condition-app-v2:latest
```

Check container health:

```bash
docker ps
```

View application logs:

```bash
docker logs bridge-app
```

Stop the container:

```bash
docker stop bridge-app
```

Restart the container:

```bash
docker start bridge-app
```

Access the application at:

http://localhost:8501

Local Docker deployment has been verified with a
running and healthy container.

## Data Drift Monitoring

```bash
python src/monitor_drift.py
```

The monitoring system uses:

- Kolmogorov-Smirnov tests for numerical features.
- Chi-Square tests for categorical features.

### Verified Monitoring Results

| Metric | Result |
|---|---:|
| Reference samples | 473 |
| Inference records | 50 |
| Monitored features | 4 |
| Drifted features | 0 |
| Detected drift share | 0.0% |

Generated reports:

- reports/drift_report.json
- reports/drift_report.html
- reports/drift_alert.md

## Automated Testing

```bash
python -m pytest -v
```

Latest verified local test results:

- Total tests: 11
- Passed: 11
- Failed: 0
- Execution time: 5.22 seconds

## Continuous Integration

GitHub Actions is configured to automate:

1. Repository checkout.
2. Python environment setup.
3. Dependency installation.
4. DVC pipeline reproduction.
5. Automated testing.
6. Docker image building.

Workflow configuration:

.github/workflows/main.yaml

Remote workflow execution is pending verification.

## Future Enhancements

- Cloud deployment
- Remote DVC storage
- Scheduled drift monitoring
- Automated model retraining
- Model registry integration
- Automated continuous deployment
- Real-time infrastructure sensor integration

## Disclaimer

This project is an academic machine learning prototype.
Predictions and model scores do not represent actual
bridge failure probabilities and must not replace
professional structural engineering inspections.

## Conclusion

BridgeGuard ML demonstrates an end-to-end machine
learning lifecycle by integrating model development,
experiment tracking, reproducible pipelines, automated
testing, drift monitoring and local Docker deployment.
