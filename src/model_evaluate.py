from src.logger import logger 
from sklearn.metrics import classification_report

def model_evaluate(y_test,y_pred):
    try:
        logger.info(f"model evaluation started......")
        report = classification_report(y_test, y_pred)

        logger.info(f"Classification Report:\n{report}")

        return report
        logger.info(f"model evaluation completed......")
    
    except Exception as e:
        logger.error(f"Error occurred while evaluating the model: {e}")
    raise
