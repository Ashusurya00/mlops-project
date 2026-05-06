import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import get_logger

logger = get_logger(__name__)

class DataPreprocessing:
    def __init__(self):
        pass

    def initiate_data_preprocessing(self, df: pd.DataFrame):
        logger.info("Entered the data preprocessing method")
        try:
            # Basic cleaning: Replace '?' with mode or a specific value
            df = df.replace('?', 'UNKNOWN')
            
            # Drop policy_id as it's just an identifier
            if 'policy_id' in df.columns:
                df = df.drop(columns=['policy_id'])
            
            # Define features and target
            X = df.drop(columns=['fraud_reported'])
            y = df['fraud_reported']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            logger.info("Data split into train and test sets")
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logger.error(f"Exception occurred in data preprocessing: {str(e)}")
            raise e
