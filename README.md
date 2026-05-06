# Insurance Fraud Detection System

An end-to-end MLOps project for detecting insurance fraud using synthetic data, experiment tracking, and containerization.

## Project Structure

```text
project/
│
├── data/               # Raw and processed data
├── notebooks/          # Exploratory Data Analysis
├── src/                # Modular source code
│   ├── logger.py
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── model_evaluation.py
├── models/             # Saved model artifacts
├── pipelines/          # Orchestration pipelines
├── tests/              # Unit and integration tests
├── .github/workflows/  # CI/CD pipelines
├── app.py              # FastAPI application
├── requirements.txt    # Project dependencies
├── Dockerfile          # Container configuration
├── docker-compose.yml  # Multi-container setup
└── README.md           # Project documentation
```

## Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd mlopsproject
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Initialize DVC
```bash
dvc init
```

### 5. Run the Training Pipeline
This will generate synthetic data, train the model, and log metrics to MLflow.
```bash
python pipelines/training_pipeline.py
```

### 6. View MLflow UI
```bash
mlflow ui
```

### 7. Run the API locally
```bash
uvicorn app:app --reload
```

## Docker Execution

To run the full stack (API + MLflow) using Docker Compose:
```bash
docker-compose up --build
```

Access the API at `http://localhost:8000/docs` and MLflow at `http://localhost:5000`.

## CI/CD Pipeline

The project includes a GitHub Actions workflow (`.github/workflows/main.yml`) that:
1. Installs dependencies.
2. Runs the training pipeline.
3. Executes tests.
4. Builds the Docker image.

## Features
- **Modular Code**: Separate components for ingestion, preprocessing, and training.
- **Experiment Tracking**: Full metrics and parameter logging via MLflow.
- **Model Versioning**: Preprocessor and model saved as joblib files.
- **Production Ready**: Containerized with Docker and served via FastAPI.
