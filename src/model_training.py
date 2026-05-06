import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from src.logger import get_logger
import joblib
import os

logger = get_logger(__name__)

class ModelTrainer:
    def __init__(self):
        pass

    def initiate_model_trainer(self, X_train, y_train):
        logger.info("Entered the model training method")
        try:
            with mlflow.start_run():
                n_estimators = 100
                max_depth = 10
                
                rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
                rf.fit(X_train, y_train)
                
                # Log parameters and model
                mlflow.log_param("n_estimators", n_estimators)
                mlflow.log_param("max_depth", max_depth)
                mlflow.sklearn.log_model(rf, "model")
                
                # Save locally as well
                os.makedirs('models', exist_ok=True)
                joblib.dump(rf, 'models/model.joblib')
                
                logger.info("Model training completed and logged to MLflow")
                return rf
        except Exception as e:
            logger.error(f"Exception occurred in model training: {str(e)}")
            raise e
