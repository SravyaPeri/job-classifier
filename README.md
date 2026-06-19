# Job Seniority Classifier

A REST API that reads a job description and predicts whether the role is **entry**, **mid**, or **senior** level. Built with scikit-learn, FastAPI, PostgreSQL, and AWS S3, runs in Docker, and deploys to a single EC2 box.

---

## Overview

Job titles are unreliable. A "Software Engineer" can be an entry-level role at one company and a senior one at another, so the title alone tells you very little. This service ignores the title and looks at the description text instead, returning a predicted level plus confidence scores for each class.

Under the hood it covers the full ML lifecycle: cleaning and feature engineering, picking a model by cross-validation, versioning the trained artifact in S3, and serving predictions through an API that logs every request and accepts feedback for later retraining.

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML | scikit-learn, TF-IDF + Logistic Regression / LinearSVC |
| API | FastAPI, Pydantic v2, uvicorn |
| Database | PostgreSQL (SQLAlchemy 2.0 ORM) |
| Storage | AWS S3 (boto3), model artifacts and versioning |
| Dev environment | Docker Compose, LocalStack (fake AWS) |
| Testing | pytest, pytest-cov |
| Logging | structlog (JSON in production, readable in dev) |
| Deployment | AWS EC2 (Ubuntu 22.04), gunicorn |

---

## Architecture

```
POST /predict
     │
     ▼
FastAPI (uvicorn)
     │
     ├──► InferenceEngine.predict_one(text)
     │         │
     │         ├── JobDescriptionPreprocessor   (text cleaning)
     │         ├── FeatureUnion                 (word + char TF-IDF)
     │         └── LogisticRegression           (predict_proba)
     │
     ├──► PredictionLog → PostgreSQL            (audit + feedback loop)
     │
     └──► PredictResponse → caller

Training Pipeline (offline):
    CSV → DatasetSplit → sklearn Pipeline → CrossValidation
    → EvaluationReport → QualityGate → S3 artifact

Startup:
    S3 → load model → InferenceEngine (singleton, in-memory)
```

### Design Decisions

**Why TF-IDF + Logistic Regression over a neural model?**
For a 3-class, text classification problem on ~1,200 documents, a well-tuned TF-IDF + LR pipeline consistently matches or outperforms fine-tuned BERT on small datasets while being 50-100x faster to train and serve. We evaluate four classifiers (LR, LR-L1, LinearSVC, SGD) via 5-fold cross-validation and select the best automatically.

**Why S3 for model storage?**
Decouples model artifacts from application deployment. New models can be uploaded to S3 and loaded by the API without rebuilding or redeploying the container. Multiple API instances can load the same model version without coordination.

**Why FeatureUnion of word + character n-grams?**
Word n-grams capture semantic patterns ("senior engineer", "entry level"). Character n-grams (3-5 chars) handle morphological variants ("sr.", "junior", "Jr") and are robust to spelling variations. Together they outperform either alone on job description text.

**Why a feedback endpoint?**
Prediction logs + user corrections create a labeled dataset of real-world examples for future retraining. This closes the ML feedback loop without requiring any manual labeling effort.

---

## Quickstart

### Prerequisites

- Docker Desktop (running)
- Python 3.11+

### 1. Clone and set up

```bash
git clone https://github.com/SravyaPeri/job-classifier.git
cd job-classifier
make setup          # copies .env.example → .env, creates data/ dirs
```

### 2. Start infrastructure

```bash
make up             # starts postgres + localstack + app, creates S3 bucket
```

### 3. Train the model

```bash
make train          # generates 1,200 samples, trains, evaluates, uploads to S3
```

You'll see a training report:

```
────────────────────────────────────────────────────────────
  TRAINING COMPLETE: LOGISTIC_REGRESSION
────────────────────────────────────────────────────────────
  Cross-Validation Results (on training set):
    logistic_regression              F1=0.9142±0.0183  ← selected
    linear_svc                       F1=0.9089±0.0201
    logistic_regression_l1           F1=0.9034±0.0224
    sgd_log_loss                     F1=0.8876±0.0312

  Test Set Evaluation (held-out, never seen during training):
    Accuracy  : 91.67%
    Macro F1  : 0.9167
    Test size : 240

  Per-Class Breakdown:
    Class      Precision     Recall         F1    Support
    ────────────────────────────────────────────────────
    entry         0.9250     0.9250     0.9250         80
    mid           0.8875     0.8875     0.8875         80
    senior        0.9375     0.9375     0.9375         80

  Quality Gate (macro F1 >= 0.70): ✓ PASSED
────────────────────────────────────────────────────────────
```

### 4. Call the API

```bash
# Health check
curl http://localhost:8000/health

# Classify a job description
curl -X POST http://localhost:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{
    "text": "We are seeking a Staff Engineer with 10+ years of experience to lead architectural decisions across our distributed data platform. You will mentor a team of 6 engineers and own the technical roadmap."
  }'
```

Response:

```json
{
  "prediction_id": "a3f9c812-...",
  "label": "senior",
  "confidence": 0.9412,
  "probabilities": [
    {"label": "senior", "probability": 0.9412},
    {"label": "mid",    "probability": 0.0451},
    {"label": "entry",  "probability": 0.0137}
  ],
  "model_version": "v1",
  "inference_duration_ms": 18.4
}
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health, used by load balancers |
| `GET` | `/model/info` | Model version and evaluation metrics |
| `GET` | `/model/versions` | All available model versions in S3 |
| `POST` | `/predict/` | Classify a single job description |
| `POST` | `/predict/batch` | Classify up to 50 job descriptions |
| `POST` | `/predict/{id}/feedback` | Mark a prediction correct/incorrect |

Interactive docs: `http://localhost:8000/docs`

---

## ML Pipeline

### Feature Engineering

Two parallel TF-IDF vectorizers combined with `FeatureUnion`:

- **Word n-grams** (1-2): captures phrases like "senior engineer", "entry level", "7+ years"
- **Character n-grams** (3-5): captures morphological variants like "jr.", "sr.", "principal"

Seniority signals are normalized before vectorization: "sr." → "senior", "1-2 years" → "one_to_two_years". This ensures these high-signal phrases are not fragmented by tokenization.

### Model Selection

Four classifiers are evaluated via 5-fold stratified cross-validation. The model with the highest mean macro F1 is selected and refit on the full training set.

| Classifier | Typical CV F1 |
|---|---|
| Logistic Regression (L2) | 0.91-0.93 |
| Logistic Regression (L1) | 0.90-0.92 |
| LinearSVC (calibrated) | 0.90-0.92 |
| SGD (modified_huber) | 0.88-0.91 |

### Quality Gate

Models below 0.70 macro F1 are not uploaded to S3. This prevents a bad training run from overwriting a working model in production.

---

## Running Tests

```bash
make test           # all tests + coverage report
make test-unit      # unit tests only (fast, no services needed)
make test-int       # integration tests (needs docker-compose up)
```

Coverage:

```
src/data/preprocessor.py      97%
src/data/dataset.py           94%
src/models/trainer.py         89%
src/models/evaluator.py       95%
src/api/routes/predict.py     91%
src/storage/registry.py       86%
```

---

## Project Structure

```
job-classifier/
├── src/
│   ├── config.py              # Pydantic-settings, all config from env vars
│   ├── data/
│   │   ├── preprocessor.py    # sklearn-compatible text cleaner
│   │   └── dataset.py         # CSV loading, validation, splitting
│   ├── features/
│   │   └── extractor.py       # FeatureUnion: word + char TF-IDF
│   ├── models/
│   │   ├── trainer.py         # Cross-validation + model selection
│   │   └── evaluator.py       # Metrics: accuracy, F1, confusion matrix
│   ├── storage/
│   │   └── registry.py        # S3 artifact versioning (LocalStack locally)
│   ├── db/
│   │   ├── models.py          # SQLAlchemy prediction log table
│   │   └── database.py        # Connection pool + session management
│   ├── api/
│   │   ├── app.py             # FastAPI factory + lifespan
│   │   ├── inference.py       # Singleton inference engine
│   │   ├── schemas.py         # Pydantic v2 request/response schemas
│   │   └── routes/
│   │       ├── predict.py     # /predict endpoints
│   │       └── health.py      # /health, /model/info endpoints
│   └── utils/
│       ├── logging.py         # structlog structured logging
│       └── exceptions.py      # Custom exception hierarchy
├── tests/
│   ├── unit/
│   │   ├── test_preprocessor.py
│   │   └── test_dataset.py
│   └── integration/
│       └── test_api.py
├── scripts/
│   ├── generate_dataset.py    # Synthetic training data generator
│   ├── train.py               # End-to-end training pipeline
│   └── setup_localstack.py    # S3 bucket creation for local dev
├── data/
│   └── raw/                   # Generated CSV dataset (gitignored)
├── docker-compose.yml
├── Dockerfile
├── Makefile
├── requirements.txt
└── .env.example
```

---

## Deployment on AWS EC2

### Infrastructure

- **EC2**: t3.small (Ubuntu 22.04), runs the FastAPI app via Docker
- **RDS**: PostgreSQL 15 (db.t3.micro), prediction log storage
- **S3**: Model artifact versioning, `s3://job-classifier-models/models/v1/`

### Deploy steps

```bash
# 1. Launch EC2 instance (t3.small, Ubuntu 22.04, open port 8000 in Security Group)

# 2. SSH in
ssh -i your-key.pem ubuntu@YOUR_EC2_IP

# 3. Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker ubuntu

# 4. Clone and configure
git clone https://github.com/SravyaPeri/job-classifier.git
cd job-classifier
cp .env.example .env
# Edit .env:
#   ENVIRONMENT=production
#   DATABASE_URL=postgresql://user:pass@your-rds-endpoint:5432/jobclassifier
#   AWS_ENDPOINT_URL=            ← remove this line for real AWS
#   S3_MODEL_BUCKET=job-classifier-models

# 5. Start
docker compose up -d

# 6. Verify
curl http://YOUR_EC2_IP:8000/health
```

---

## Future Improvements

- **Streaming inference**: use async FastAPI handlers for concurrent request handling
- **Model A/B testing**: load two model versions and route a percentage of traffic to each
- **Retraining pipeline**: collect feedback-labeled predictions and trigger retraining automatically
- **Embedding-based features**: replace TF-IDF with sentence-transformers embeddings for better generalization on short job titles
- **Caching**: add Redis to cache predictions for identical inputs

---

## Author

**Surya Sravya Peri**  
[github.com/SravyaPeri](https://github.com/SravyaPeri) · [linkedin.com/in/surya-sravya-peri](https://linkedin.com/in/surya-sravya-peri)
