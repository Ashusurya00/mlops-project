import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.logger import get_logger

logger = get_logger(__name__)

class ModelEvaluation:
    def __init__(self):
        pass

    def initiate_model_evaluation(self, model, X_test, y_test):
        logger.info("Entered the model evaluation method")
        try:
            predictions = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(y_test, predictions)
            recall = recall_score(y_test, predictions)
            f1 = f1_score(y_test, predictions)
            
            logger.info(f"Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1: {f1}")
            
            # Log metrics to MLflow
            # Note: This assumes it's called within an active MLflow run or we start a new one
            if mlflow.active_run():
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1_score", f1)
            else:
                with mlflow.start_run():
                    mlflow.log_metric("accuracy", accuracy)
                    mlflow.log_metric("precision", precision)
                    mlflow.log_metric("recall", recall)
                    mlflow.log_metric("f1_score", f1)
            
            return accuracy
        except Exception as e:
            logger.error(f"Exception occurred in model evaluation: {str(e)}")
            raise e
