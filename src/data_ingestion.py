import pandas as pd
import os
from src.logger import get_logger

logger = get_logger(__name__)

class DataIngestion:
    def __init__(self, data_path: str):
        self.data_path = data_path

    def initiate_data_ingestion(self):
        logger.info("Entered the data ingestion method")
        try:
            df = pd.read_csv(self.data_path)
            logger.info(f"Read the dataset from {self.data_path}")
            
            return df
        except Exception as e:
            logger.error(f"Exception occurred in data ingestion: {str(e)}")
            raise e
