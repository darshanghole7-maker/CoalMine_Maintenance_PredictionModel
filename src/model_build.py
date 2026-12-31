from flaml import AutoML
from src.logger import logger
from pathlib import Path
import pickle

# define path_lib
path_lib = Path(__file__).parent.parent

# define path for logs and models 
path_logs = path_lib / "logs"
path_models = path_lib / "models"

 # If folder do not exist, create it
path_logs.mkdir(parents = True, exist_ok = True)
path_models.mkdir(parents = True, exist_ok = True)

def model_build(X_train_resample,y_train_resample):
    try:
        # define automation model using flaml library
        automl = AutoML()
        automl_settings = {
            "time_budget": 60,  # in seconds
            "metric": 'accuracy',
            "task": 'classification',
            "log_file_name": path_logs / "flaml.log",
        }
        automl.fit(X_train_resample, 
                   y_train_resample, 
                   **automl_settings)

        # saving pickle file of the model
        model_path = path_models / "automl_model.pkl"


        # process of serialization of the model using pickle

        with open(model_path,"wb") as f:
            pickle.dump(automl,f)

        return automl    
        
    except Exception as e:
        logger.exception(f"Exception occurred while model_build function: {e}")
        raise 

