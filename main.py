from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_build import model_build
from src.model_evaluate import model_evaluate
from src.model_prediction import model_prediction


def main():
    # Step1: Data Ingestion
    df = data_ingestion()

    # step 2: data_preprocessing 

    X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)

    # step 3: model_build
    automl =  model_build(X_train_resample,y_train_resample)

    # step 4: model_prediction 
    y_pred = model_prediction(automl, X_test_transform)

    # step 5: model_evaluate
    report = model_evaluate(y_test,y_pred)
    print(report)
    

main()


