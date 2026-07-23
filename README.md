#  AI-Powered Financial Fraud Detection System

> An end-to-end Machine Learning system for detecting fraudulent financial transactions using multiple ML algorithms, SHAP Explainability, Flask REST APIs, Interactive Dashboard, Docker, and SQLite.

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)

![Flask](https://img.shields.io/badge/Flask-Web%20API-black?style=for-the-badge&logo=flask)

![Machine Learning](https://img.shields.io/badge/Machine-Learning-green?style=for-the-badge)

![Docker](https://img.shields.io/badge/Docker-Containerized-blue?style=for-the-badge&logo=docker)

![GitHub](https://img.shields.io/badge/GitHub-Open%20Source-black?style=for-the-badge&logo=github)

![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</p>

---


#  Live Demo

 **Try the deployed application here:**

**https://ai-fraud-detection-gzgx.onrender.com**

> **Note:** This project is hosted on the Render Free Plan. If the application has been inactive, the first request may take **30–60 seconds** while the service wakes up.

---


## Project Overview

Financial fraud causes billions of dollars in losses every year. This project demonstrates how Machine Learning can be used to detect fraudulent transactions in real time through an interactive web application.

The system performs:

- Data preprocessing and feature engineering
- Multiple ML model training and evaluation
- Hyperparameter tuning
- Fraud prediction
- SHAP Explainability
- REST API services
- Interactive analytics dashboard
- Docker deployment

---


##  Table of Contents

- Project Overview
- Features
- Technology Stack
- Project Architecture
- Folder Structure
- Installation
- Docker Setup
- Machine Learning Pipeline
- Model Performance
- Dashboard
- API Documentation
- Explainability (SHAP)
- Testing
- Future Improvements
- Author

---

# ✨ Features

##  Machine Learning

- Multiple Machine Learning models for fraud detection
- Hyperparameter tuning for performance optimization
- Automated model comparison and evaluation
- Production-ready model promotion pipeline
- Feature engineering and preprocessing pipeline
- Handles highly imbalanced datasets using SMOTE and class weighting

---

##  Explainable AI

- SHAP-based feature importance analysis
- Global feature importance visualization
- Individual prediction explanations
- Waterfall plots for fraud predictions

---

##  Web Application

- Interactive Flask web application
- Single transaction fraud prediction
- Batch CSV prediction support
- RESTful API endpoints
- Real-time prediction responses

---

##  Analytics Dashboard

- Fraud probability visualization
- Risk distribution charts
- Historical prediction trends
- Feature importance dashboard
- Interactive charts powered by Chart.js

---

##  Database

- SQLite integration
- Prediction history storage
- Analytics generation
- Dashboard reporting

---

##  Deployment

- Docker support
- Docker Compose configuration
- Environment variable support
- Production-ready project structure

---

#  Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python 3.11 |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, Imbalanced-learn |
| Explainable AI | SHAP |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Charts | Chart.js |
| Database | SQLite |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Containerization | Docker, Docker Compose |
| Testing | PyTest |
| Version Control | Git & GitHub |

---

#  Machine Learning Models

The project compares multiple machine learning algorithms before promoting the best-performing model for production.

| Model | Purpose |
|--------|----------|
| Logistic Regression | Baseline classification model |
| Logistic Regression + SMOTE | Improved minority class detection |
| Random Forest | Ensemble learning |
| Tuned Random Forest | Hyperparameter optimized |
| XGBoost | Gradient boosting classifier |
| Tuned XGBoost | Production model candidate |
| LightGBM | Fast gradient boosting |
| Isolation Forest | Unsupervised anomaly detection |

---

#  Project Highlights

- End-to-End Machine Learning Pipeline
- Production-ready Flask REST API
- Interactive Fraud Detection Dashboard
- Explainable AI using SHAP
- Automated Model Evaluation
- Dockerized Application
- Unit Tested with PyTest
- Clean Modular Project Architecture
- GitHub Portfolio Ready

---

#  System Architecture

```text
                        ┌──────────────────────────┐
                        │        End User          │
                        └────────────┬─────────────┘
                                     │
                                     ▼
                     ┌────────────────────────────────┐
                     │     Flask Web Application       │
                     │  (HTML • CSS • JavaScript UI)  │
                     └────────────┬───────────────────┘
                                  │
                ┌─────────────────┼─────────────────┐
                │                 │                 │
                ▼                 ▼                 ▼
      Prediction API      Analytics API      Batch Upload API
                │                 │                 │
                └─────────────────┼─────────────────┘
                                  ▼
                     ┌──────────────────────────────┐
                     │      Prediction Engine       │
                     │  Feature Engineering         │
                     │  Data Validation             │
                     └────────────┬─────────────────┘
                                  │
                                  ▼
                  ┌─────────────────────────────────┐
                  │    Production ML Model          │
                  │ (Tuned XGBoost / Best Model)    │
                  └────────────┬────────────────────┘
                               │
                  ┌────────────┴────────────┐
                  ▼                         ▼
         SHAP Explainability         SQLite Database
                  │                         │
                  └────────────┬────────────┘
                               ▼
                     Dashboard & Reports
```

---

#  Project Structure

```text
AI-Fraud-Detection/
│
├── config/                 # Configuration files
├── data/                   # Dataset and processed data
├── database/               # SQLite database and utilities
├── models/                 # Trained ML models
├── notebooks/              # Exploratory Data Analysis
├── reports/                # Evaluation reports
├── src/
│   ├── preprocessing/      # Data preprocessing
│   ├── prediction/         # Prediction & SHAP
│   ├── training/           # Model training
│   └── utils/              # Helper utilities
│
├── static/
│   ├── css/
│   ├── images/
│   └── js/
│
├── templates/              # HTML templates
├── tests/                  # Unit tests
│
├── app.py                  # Flask application
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

#  Machine Learning Workflow

```text
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Train-Test Split
      │
      ▼
Imbalance Handling (SMOTE / Class Weight)
      │
      ▼
Train Multiple ML Models
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Model Evaluation
      │
      ▼
Best Model Selection
      │
      ▼
Model Promotion
      │
      ▼
Production Prediction API
      │
      ▼
Dashboard + SHAP Explainability
```

---

#  Application Workflow

```text
User
 │
 ▼
Upload CSV / Enter Transaction
 │
 ▼
Flask API
 │
 ▼
Input Validation
 │
 ▼
Feature Engineering
 │
 ▼
Load Production Model
 │
 ▼
Fraud Prediction
 │
 ├──────────────► Store Prediction in Database
 │
 ├──────────────► Generate SHAP Explanation
 │
 ▼
Display Prediction on Dashboard
```
---

#  Prerequisites

Before running this project, ensure you have the following installed:

- Python 3.11 or later
- Git
- Docker & Docker Compose (Optional)
- pip (Python package manager)

---

#  Installation

## 1️ Clone the Repository

```bash
git clone https://github.com/ritik-tech07/AI-Fraud-Detection.git
cd AI-Fraud-Detection
```

---

## 2️ Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3️ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4️ Run the Application

```bash
python app.py
```

The application will start on:

```
http://127.0.0.1:5000
```

---

#  Run with Docker

Build and start the application:

```bash
docker-compose up --build
```

Run in detached mode:

```bash
docker-compose up -d
```

Stop the application:

```bash
docker-compose down
```

---

#  Application Access

After starting the application, open your browser:

| Service | URL |
|----------|-----|
| Web Dashboard | http://127.0.0.1:5000 |
| Health API | http://127.0.0.1:5000/api/health |
| Model Status | http://127.0.0.1:5000/api/model-status |

---

#  API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/api/health` | Check application health |
| GET | `/api/model-status` | Verify model availability |
| POST | `/api/predict` | Predict a single transaction |
| POST | `/api/predict-batch` | Upload CSV for batch prediction |
| GET | `/api/analytics/summary` | Dashboard summary |
| GET | `/api/analytics/risk-distribution` | Fraud risk distribution |
| GET | `/api/analytics/trend` | Prediction trends |
| GET | `/api/analytics/top-features` | SHAP feature importance |

---

#  Environment Variables

Create a `.env` file (or copy `.env.example`) and configure the required values.

Example:

```env
FLASK_ENV=development
SECRET_KEY=your_secret_key
DATABASE_PATH=database/fraud_detection.db
MODEL_PATH=models/production/model.pkl
SCALER_PATH=models/production/scaler.pkl
```

> **Note:** Never commit your actual `.env` file to GitHub. Use `.env.example` as a template.

---

#  Dataset

This project uses the **Credit Card Fraud Detection Dataset**, a highly imbalanced real-world dataset containing anonymized financial transaction records.

### Dataset Characteristics

| Attribute | Value |
|-----------|------:|
| Total Transactions | 284,807 |
| Fraudulent Transactions | 492 |
| Legitimate Transactions | 284,315 |
| Fraud Rate | 0.172% |
| Features | 30 |
| Target Variable | Class |

> **Note:** Due to licensing and repository size considerations, the raw dataset is not included in this repository.

---

#  Data Preprocessing Pipeline

The following preprocessing steps are applied before model training:

- Missing value validation
- Duplicate record removal
- Feature scaling using StandardScaler
- Train/Test split
- Class imbalance handling
- Feature engineering
- Production feature consistency validation

---

#  Handling Class Imbalance

Fraud detection datasets are extremely imbalanced.

This project evaluates multiple strategies:

- SMOTE (Synthetic Minority Oversampling Technique)
- Class Weight balancing
- Baseline training without resampling
- Isolation Forest for anomaly detection

The performance of each strategy is compared before selecting the final production model.

---

#  Model Training Pipeline

The following models were trained and evaluated:

| Model | Type |
|--------|------|
| Logistic Regression | Linear Classification |
| Logistic Regression + SMOTE | Oversampling |
| Random Forest | Ensemble Learning |
| Tuned Random Forest | Optimized Ensemble |
| XGBoost | Gradient Boosting |
| Tuned XGBoost | Hyperparameter Optimized |
| LightGBM | Gradient Boosting |
| Isolation Forest | Unsupervised Anomaly Detection |

Every model is evaluated using a common evaluation pipeline to ensure fair comparison.

---

#  Model Evaluation Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Precision-Recall Curve
- Confusion Matrix

Since fraud detection involves highly imbalanced data, greater emphasis is placed on **Recall**, **Precision**, and **ROC-AUC** rather than overall accuracy.

---

#  Model Performance

Multiple machine learning algorithms were evaluated on the Credit Card Fraud Detection dataset using six evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and PR-AUC.

Since fraud detection is a highly imbalanced classification problem, model selection was based on the overall balance of these metrics rather than accuracy alone. After comparing all candidate models, **XGBoost** delivered the best overall performance and was selected as the production model.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|--------|---------:|----------:|--------:|----------:|---------:|---------:|
|  **XGBoost** | **99.95%** | **93.51%** | **75.79%** | **83.72%** | **97.58%** | **83.14%** |
| Random Forest | 99.94% | 88.46% | 72.63% | 79.77% | 96.53% | 78.68% |
| Isolation Forest | 99.73% | 19.39% | 20.00% | 19.69% | 93.27% | 11.00% |
| Logistic Regression | 97.47% | 5.51% | 87.37% | 10.36% | 96.92% | 66.94% |
| Logistic Regression + SMOTE | 97.28% | 5.14% | 87.37% | 9.71% | 96.63% | 68.75% |
| LightGBM | 88.67% | 1.19% | 81.05% | 2.34% | 84.87% | 1.00% |

###  Selected Production Model

**XGBoost** was selected as the final production model because it achieved the best overall balance between **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **PR-AUC**, while maintaining an excellent **99.95% accuracy**. This makes it highly effective at identifying fraudulent transactions while minimizing false positives and false negatives.

---

##  ROC Curve Comparison

The ROC (Receiver Operating Characteristic) curves compare the true positive rate against the false positive rate for all evaluated models. XGBoost achieved the highest ROC-AUC, demonstrating the strongest overall discriminative capability for fraud detection.

<p align="center">
  <img width="100%" alt="ROC Curve Comparison" src="https://github.com/user-attachments/assets/cd62db09-bd2e-4ad4-8f7c-e880db1c3853"> 
</p>

---

##  Precision–Recall Curve Comparison

The Precision–Recall curves provide a more informative evaluation for highly imbalanced datasets such as fraud detection. XGBoost achieved the highest PR-AUC, indicating the best balance between precision and recall when identifying fraudulent transactions.

<p align="center">
  <img width="100%" alt="ROC Curve Comparison" src="https://github.com/user-attachments/assets/b6974861-dbaa-4b4f-900b-869d4f9b63cf"> 
</p>

---

#  Production Model

After comparing all candidate models, the best-performing model is promoted to production.

The production bundle contains:

- Trained Model
- Feature Scaler
- Feature Metadata
- Manifest File

This bundle is loaded automatically by the Flask application during inference.

---

#  Explainable AI (SHAP)

To improve model transparency, SHAP (SHapley Additive exPlanations) is integrated into the prediction pipeline.

The application provides:

- Global Feature Importance
- Local Prediction Explanation
- SHAP Summary Plot
- SHAP Beeswarm Plot
- SHAP Waterfall Plot

These explanations help understand why a transaction is classified as fraudulent.

---

##  Global Feature Importance (SHAP Summary)

The SHAP summary plot explains how each feature contributes to fraud predictions across the entire dataset. Features are ranked by their overall impact on the model, providing global interpretability of the XGBoost classifier.

<p align="center">
  <img width="100%" alt="SHAP Summary Plot" src="https://github.com/user-attachments/assets/bda39ebd-f07a-42fe-83dd-fab98437c1bd">
</p>

---

#  Model Evaluation Visualizations

The following evaluation artifacts are generated during model training:

- ROC Curve Comparison
- Precision-Recall Curve
- Confusion Matrices
- SHAP Summary Plot
- SHAP Feature Importance
- Correlation Heatmap
- Feature Distribution Charts

> These visualizations are available in the `static/images/` directory.

---

#  Application Preview

##  Dashboard Overview

<p align="center">
  <img width="100%" alt="Dashboard" src="https://github.com/user-attachments/assets/ecaf2658-a973-49d8-8dac-62b79f050c73">
</p>
---

##  Single Transaction Prediction

Predict fraud probability for an individual transaction with real-time SHAP explainability.

<p align="center">
  <img width="100%" alt="Single Transaction Prediction" src="https://github.com/user-attachments/assets/d50ddb8b-f51c-42c5-bf02-35d29b46e0b8">
</p>

---

##  Batch CSV Upload

Upload a CSV file to perform fraud detection on multiple transactions simultaneously.

<p align="center">
  <img width="100%" alt="Batch CSV Upload" src="https://github.com/user-attachments/assets/febbd8d3-abd4-4954-8f93-4266bd1eb03a">
</p>

---

##  Model Performance Comparison

Performance comparison across all trained machine learning models.

<p align="center">
  <img width="100%" alt="Model Comparison" src="https://github.com/user-attachments/assets/d166f0b4-68ac-4170-a8ec-fec5f0fdfa2e">
</p>

---

##  SHAP Explainability

Visual explanation showing which features contributed most to a fraud prediction.

<p align="center">
  <img width="100%" alt="SHAP Waterfall Explanation" src="https://github.com/user-attachments/assets/fb6e7cc4-61ab-4c31-8743-cfb451ca3c71">
</p>

---

##  Docker Deployment

The application is fully containerized using Docker and Docker Compose.

<p align="center">
  <img width="100%" alt="Docker Deployment" src="https://github.com/user-attachments/assets/07557995-5e04-4d32-8595-ce917f232dd8">
</p>

---

#  Project Results

## Key Achievements

- ✅ Built an end-to-end fraud detection system using Machine Learning
- ✅ Compared multiple supervised and unsupervised ML algorithms
- ✅ Implemented SHAP Explainable AI for model interpretability
- ✅ Developed an interactive Flask-based analytics dashboard
- ✅ Added batch CSV prediction support
- ✅ Containerized the application using Docker and Docker Compose
- ✅ Implemented REST APIs for prediction and analytics
- ✅ Added automated testing using PyTest
- ✅ Published the complete source code on GitHub

---

#  Future Enhancements

Planned improvements include:

- Multi-cloud deployment (AWS / Azure / GCP)
- User authentication and role-based access
- Real-time fraud monitoring using streaming data
- Model retraining pipeline with CI/CD
- MLflow integration for experiment tracking
- PostgreSQL/MySQL support
- Kubernetes deployment
- Email/SMS fraud alerts
- Interactive business intelligence dashboards

---

#  Contributing

Contributions, issues, and feature requests are welcome.

If you'd like to improve this project:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Submit a Pull Request

---

#  License

This project is licensed under the **MIT License**.

---

#  Author

**Ritik**

B.Tech Computer Science (AI & ML)
Lovely Professional University

### Connect with me

- GitHub: https://github.com/ritik-tech07
- LinkedIn: https://www.linkedin.com/in/voxel144hz

---

#  Support

If you found this project helpful:

- ⭐ Star this repository
- 🍴 Fork the project
- 📢 Share it with others

---

<p align="center">

Made with ❤️ using Python, Flask, Docker, and Machine Learning.

</p>
