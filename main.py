from src.logger import logging
from src.exception import CustomeException
import os
import sys
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.model_trainer import ModelTrainer
if __name__=="__main__":
    try:
        # Step: 1 Data Ingestion
        data_ingestion = DataIngestion()
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
        logging.info("data ingestion has completed")
        
        # step: 2 Data validation
        data_validation = DataValidation(train_data_path,test_data_path)
        data_validation.initiate_data_validation()
        logging.info("data validation completed")
        
        
        # Step: 3 Data Transformation
        data_transformer = DataTransformation()
        train_arr, test_arr, _ = data_transformer.initiate_data_transformation(train_data_path,test_data_path)
        logging.info("data transformation completed")
        
    
        # Step 4: Train Model
        model_trainer = ModelTrainer()
        best_model_name, best_score, best_model = model_trainer.initiate_model_trainer(train_arr, test_arr)
        print(f" Best Model: {best_model_name} with R2 score: {best_score}")
                
        
    except Exception as e:
        raise CustomeException(e,sys)



# logging.info("logging has started")

# try:
#     a =  1/0
#     logging.info("one divided by zero")
# except Exception as e:
#     raise CustomeException(e,sys)