import dagshub
import pandas as pd
import numpy as np
import mlflow
import os
import gc
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
import xgboost as xgb
import config as conf
import warnings
warnings.filterwarnings('ignore')

def reduce_mem_usage(df):
    before_memory = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')
    curr_memory = df.memory_usage().sum() / 1024**2
    print(f"Memory usage reduced to {curr_memory:.2f} MB from {before_memory:.2f} MB")
    return df

def load_data():
    train_trans = pd.read_csv('data/ieee-fraud-detection/train_transaction.csv')
    train_id = pd.read_csv(   'data/ieee-fraud-detection/train_identity.csv')
    df = train_trans.merge(train_id, on='TransactionID', how='left')
    df = reduce_mem_usage(df)

    X = df.drop(['isFraud', 'TransactionID'], axis=1)
    y = df['isFraud']

def set_mlflow_experiment(experiment_name: str = None):
    DAGSHUB_REPO_OWNER = "lsana22"
    DAGSHUB_REPO_NAME = "IEEE-CIS-Fraud-Detection"
    DAGSHUB_TOKEN = "109a9e0277a949de64f645b50d0dba50aff2a6e3"
    DAGSHUB_URL = "https://dagshub.com/lsana22/IEEE-CIS-Fraud-Detection.mlflow"

    os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_REPO_OWNER
    os.environ["MLFLOW_TRACKING_PASSWORD"] = DAGSHUB_TOKEN
    os.environ["MLFLOW_TRACKING_URI"] = DAGSHUB_URL

    dagshub.init(repo_owner=DAGSHUB_REPO_OWNER, repo_name=DAGSHUB_REPO_NAME, mlflow=True)
    mlflow.set_tracking_uri(DAGSHUB_URL)

    if experiment_name:
        mlflow.set_experiment(experiment_name)