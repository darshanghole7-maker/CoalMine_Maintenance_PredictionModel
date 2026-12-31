from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.pipeline import Pipeline 
from sklearn.compose  import ColumnTransformer
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer,KNNImputer
from src.logger import logger 


def data_preprocessing(df):

    try:
        logger.info(f'The Data Preprocessing Started......')

        # step 1 drop the duplicates values 
        df.drop_duplicates(inplace = True)

        logger.info(f"After dropping duplicates values : {df.shape}")

        # step 2 : feature Engineering (optional)***

        # step 3: split the dataset into X and y
        X =df.drop(columns = ['record_id', 'timestamp', 
                              'mine_id', 'conveyor_id', 
                              'idler_id','failure_within_7_days'])

        
        y = df['failure_within_7_days']

        logger.info(f"Independent columns (X): {X.columns}")
        logger.info(f"target column (y): {y.name}")

        # step 4: Split the dataset into train and test: 

        X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                         test_size = 0.3,
                                                         random_state = 1)

        logger.info(f"train data shape: {X_train.shape}| test data shape {X_test.shape}")


        # step 5: split the dataset into numerical and categorical columns 

        numerical_col = X_train.select_dtypes(exclude = "object").columns
        categorical_col = X_train.select_dtypes(include = "object").columns

        # step 6: Build numerical pipeline

        numerical_pipeline = Pipeline([("imputation",KNNImputer()),
                                       ("scaling",MinMaxScaler())])

        # step 7: categorical pipeline 

        categorical_pipeline = Pipeline([("imputation",SimpleImputer(strategy = "most_frequent")),
                                         ("encoder",OneHotEncoder(handle_unknown = "ignore"))])


        # step 8: Use columnTransformer to concat numerical and categorical Pipeline

        transformer = ColumnTransformer([("numerical_pipeline",numerical_pipeline,numerical_col),
                                         
                                         ('categorical_pipeline',categorical_pipeline,categorical_col)])

        
        # step 9: Use transformer train and test data

        X_train_transform = transformer.fit_transform(X_train) #seen data
        X_test_transform = transformer.transform(X_test)   

        logger.info(f"train_transform data shape: {X_train_transform.shape}| test data shape {X_test_transform.shape}")

        
        # step 10: USe SMOTE Technique to balance the target column

        sm = SMOTE(random_state = 1)
        X_train_resample,y_train_resample = sm.fit_resample(X_train_transform,y_train)

        logger.info(f"Before Resample y_train: {y_train.shape}| After Resample y_train: {y_train_resample.shape}")


        # step 11: Return the data values 

        logger.info(f'The Data Preprocessing Completed Successfully .....')
        return X_train_resample,X_test_transform,y_train_resample,y_test                                              
                   
    
    except Exception as e:
        logger.exception(f'Exception occurs {e}')
    raise


