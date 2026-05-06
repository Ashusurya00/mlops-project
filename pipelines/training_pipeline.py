import os
import sys
from src.logger import get_logger
from src.generate_data import generate_insurance_data
from src.data_ingestion import DataIngestion
from src.data_preprocessing import DataPreprocessing
from src.feature_engineering import FeatureEngineering
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluation

logger = get_logger(__name__)

def run_pipeline():
    try:
        logger.info("Starting the training pipeline")
        
        # 1. Generate Data (Simulating raw data availability)
        if not os.path.exists('data/insurance_fraud.csv'):
            generate_insurance_data()
        
        # 2. Ingestion
        ingestion = DataIngestion('data/insurance_fraud.csv')
        df = ingestion.initiate_data_ingestion()
        
        # 3. Preprocessing
        preprocessing = DataPreprocessing()
        X_train, X_test, y_train, y_test = preprocessing.initiate_data_preprocessing(df)
        
        # 4. Feature Engineering
        fe = FeatureEngineering()
        X_train_arr, X_test_arr = fe.initiate_feature_engineering(X_train, X_test)
        
        # 5. Training
        trainer = ModelTrainer()
        model = trainer.initiate_model_trainer(X_train_arr, y_train)
        
        # 6. Evaluation
        evaluation = ModelEvaluation()
        accuracy = evaluation.initiate_model_evaluation(model, X_test_arr, y_test)
        
        logger.info(f"Pipeline completed successfully with accuracy: {accuracy}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    run_pipeline()
