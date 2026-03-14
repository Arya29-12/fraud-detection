from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier # type: ignore

def train_logistic_regression(X_train, y_train):

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model


def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=1)
    model.fit(X_train, y_train)

    return model


def train_xgboost(X_train, y_train):

    model = XGBClassifier(n_estimators=200,learning_rate=0.1,random_state=42,n_jobs=1)
    model.fit(X_train, y_train)

    return model