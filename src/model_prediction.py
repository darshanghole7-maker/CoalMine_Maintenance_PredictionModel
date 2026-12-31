
from src.logger import logger 

def model_prediction(automl,X_test_transform):

    try:
        logger.info(f"model prediction started......")

        y_pred = automl.predict(X_test_transform) # unseen data prediction

        return y_pred

        logger.info(f"model prediction completed......")

    except Exception as e:
        logger.error(f"Error occurred while making predictions: {e}")
    raise