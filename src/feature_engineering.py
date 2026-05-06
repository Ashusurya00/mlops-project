import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from src.logger import get_logger
import joblib
import os

logger = get_logger(__name__)

class FeatureEngineering:
    def __init__(self):
        self.preprocessor = None

    def initiate_feature_engineering(self, X_train: pd.DataFrame, X_test: pd.DataFrame):
        logger.info("Entered the feature engineering method")
        try:
            categorical_columns = X_train.select_dtypes(include=['object']).columns.tolist()
            numerical_columns = X_train.select_dtypes(exclude=['object']).columns.tolist()
            
            logger.info(f"Categorical columns: {categorical_columns}")
            logger.info(f"Numerical columns: {numerical_columns}")
            
            num_pipeline = Pipeline(steps=[
                ("scaler", StandardScaler())
            ])
            
            cat_pipeline = Pipeline(steps=[
                ("onehot", OneHotEncoder(handle_unknown='ignore'))
            ])
            
            self.preprocessor = ColumnTransformer([
                ("num_pipeline", num_pipeline, numerical_columns),
                ("cat_pipeline", cat_pipeline, categorical_columns)
            ])
            
            X_train_arr = self.preprocessor.fit_transform(X_train)
            X_test_arr = self.preprocessor.transform(X_test)
            
            # Save the preprocessor
            os.makedirs('models', exist_ok=True)
            joblib.dump(self.preprocessor, 'models/preprocessor.joblib')
            
            logger.info("Feature engineering completed and preprocessor saved")
            return X_train_arr, X_test_arr
        except Exception as e:
            logger.error(f"Exception occurred in feature engineering: {str(e)}")
            raise e
