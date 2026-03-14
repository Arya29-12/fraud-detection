import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE # pyright: ignore[reportMissingImports]


def load_data(path):
    df = pd.read_csv(path)
    return df


def split_features_target(df, target_column):
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def split_train_test(X, y):

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
    return X_train, X_test, y_train, y_test

