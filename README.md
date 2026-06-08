# GoViral AI 🚀

An end-to-end MLOps project that predicts Instagram post performance using Machine Learning, ZenML pipelines, MLflow experiment tracking, and model deployment.

## 📌 Project Overview

GoViral AI is designed to analyze Instagram analytics data and predict the performance category of a post based on engagement metrics, audience reach, posting time, and content characteristics.

The project demonstrates:

* Data Ingestion
* Data Cleaning
* Feature Engineering
* Model Training
* Model Evaluation
* MLflow Experiment Tracking
* MLflow Model Logging
* ZenML Pipeline Orchestration
* Model Deployment
* Batch and Real-Time Prediction

---

## 🏗️ Project Architecture

Data → Data Cleaning → Feature Engineering → Model Training → Model Evaluation → MLflow Tracking → Model Deployment → Prediction

---

## 🛠️ Tech Stack

### Machine Learning

* Python
* Scikit-Learn
* Pandas
* NumPy

### MLOps

* ZenML
* MLflow

### Deployment

* MLflow Model Serving

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/sahithimeneni06/GoViral-AI.git

cd GoViral-AI
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux/Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔧 Configure ZenML

Initialize ZenML:

```bash
zenml init
```

Check active stack:

```bash
zenml stack list
```

---

## 🏃 Run Training Pipeline

```bash
python run_pipeline.py
```

This pipeline performs:

1. Data Ingestion
2. Data Cleaning
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. MLflow Logging

---

## 📊 Start MLflow UI

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

You can monitor:

* Experiments
* Metrics
* Parameters
* Logged Models

---

## 🚀 Run Deployment Pipeline

```bash
python run_deployment.py --config deploy
```

This will:

* Load the trained model
* Create an MLflow deployment service
* Register deployment metadata

---

## 🔮 Run Prediction

```bash
python run_deployment.py --config predict
```

Sample prediction input:

```python
{
    "account_type": 0,
    "follower_count": 150000,
    "media_type": 1,
    "content_category": 2,
    "traffic_source": 0,
    "has_call_to_action": 1,
    "post_datetime": 0,
    "post_hour": 18,
    "day_of_week": 5,
    "likes": 8500,
    "comments": 420,
    "shares": 150,
    "saves": 300,
    "reach": 75000,
    "impressions": 92000,
    "engagement_rate": 11.8,
    "followers_gained": 125,
    "caption_length": 180,
    "hashtags_count": 12
}
```

---

## 📈 Model Features

* Account Type
* Follower Count
* Media Type
* Content Category
* Traffic Source
* Call To Action
* Post Timing
* Likes
* Comments
* Shares
* Saves
* Reach
* Impressions
* Engagement Rate
* Followers Gained
* Caption Length
* Hashtag Count

---

## 🎯 Model Objective

Predict the Instagram post performance bucket:

* Low Performance
* Medium Performance
* High Performance
* Viral Performance

---

## 📌 Future Improvements

* Docker Deployment
* CI/CD Integration
* Model Registry
* Monitoring Dashboard
* FastAPI Serving Layer
* Cloud Deployment (AWS/Azure/GCP)

---
