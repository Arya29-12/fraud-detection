from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE # pyright: ignore[reportMissingImports]


def split_data(X, y):
   
   # Split dataset into train and test while preserving class distribution.
    
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):
    
   # Handle class imbalance using SMOTE.
   
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train,y_train)
    return X_train_smote, y_train_smote