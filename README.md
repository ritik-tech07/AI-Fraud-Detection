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

##  Demo

>  Screenshots and demo GIF will be added here.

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

# ⚙️ Prerequisites

Before running this project, ensure you have the following installed:

- Python 3.11 or later
- Git
- Docker & Docker Compose (Optional)
- pip (Python package manager)

---

# 🚀 Installation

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