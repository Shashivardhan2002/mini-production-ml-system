
# Customer Churn Prediction – Mini Production ML System

## 1. Project Overview

This project develops a machine learning system to predict customer churn using the IBM Telco Customer Churn dataset.

The objective is to identify customers who are likely to discontinue their services and help businesses take preventive retention actions.

This project covers data preparation, model development, evaluation, production inference, performance profiling, and drift monitoring.

## 2. Dataset

Dataset: IBM Telco Customer Churn

Source:
https://raw.githubusercontent.com/IBM/telco-customer-churn/master/data/Telco-Customer-Churn.csv

- Total records: 7,043
- Original features: 20
- Target variable: Churn
- Prediction: Binary classification
- No Churn: 0
- Churn: 1

The notebook downloads the dataset and creates the training, validation, and testing partitions.

## 3. Model Development

The following models were evaluated:

- Dummy Classifier
- Logistic Regression
- Balanced Logistic Regression
- Random Forest Classifier

Balanced Logistic Regression was selected using validation performance and churn recall.

The classification threshold was tuned using the validation dataset.

Selected threshold: 0.55

## 4. Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.7663 |
| Precision | 0.5445 |
| Recall | 0.7402 |
| F1-score | 0.6275 |
| Macro F1 | 0.7286 |
| ROC-AUC | 0.8446 |
| Average Precision | 0.6586 |

Confusion Matrix:

```text
[[602, 174],
 [ 73, 208]]
```

## 5. Project Structure

```text
mini-production-ml-system/
│
├── README.md
├── requirements.txt
├── .gitignore
├── serving_app.py
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
└── artifacts/
    ├── customer_churn_model.joblib
    └── model_metadata.json
```

## 6. Installation

Clone the repository:

```bash
git clone https://github.com/Shashivardhan2002/mini-production-ml-system.git
cd mini-production-ml-system
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Run the API

Start the FastAPI server:

```bash
uvicorn serving_app:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

Prediction endpoint:

http://127.0.0.1:8000/predict

## 8. API Features

- Model loaded once when the application starts.
- Input validation using Pydantic.
- Rejects missing and unexpected fields.
- Validates numeric input boundaries.
- Supports unseen categorical values through the trained preprocessing pipeline.
- Returns churn probability and predicted class.

## 9. Performance Profiling

API latency was measured using 200 sequential requests after 10 warm-up requests.

| Metric | Result |
|---|---:|
| Mean latency | 19.760 ms |
| p50 latency | 18.780 ms |
| p95 latency | 25.125 ms |
| p99 latency | 36.326 ms |

These measurements represent sequential local testing, not concurrent production performance.

## 10. Drift Monitoring

Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests were used to compare training and test distributions.

- Features monitored: 19
- Features with low PSI drift: 19
- Features with moderate or high PSI drift: 0
- Numerical KS tests: p-values above 0.05

This is an offline comparison and does not establish that future production data will remain stable.

## 11. Model Artifacts

The trained model and its metadata are stored in the `artifacts/` directory.

- `customer_churn_model.joblib`
- `model_metadata.json`

## 12. Limitations and Future Improvements

- Evaluate the model on newer customer data.
- Monitor drift continuously after deployment.
- Add authentication and logging to the API.
- Test under concurrent API traffic.
- Explore additional models and threshold strategies.

## 13. Author

GitHub Repository:
https://github.com/Shashivardhan2002/mini-production-ml-system
