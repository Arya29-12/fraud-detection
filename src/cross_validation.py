from sklearn.model_selection import cross_val_score
import numpy as np

def perform_cross_validation(model, X, y, cv=3, scoring="f1"):

    scores = cross_val_score(model,X,y,cv=cv,scoring=scoring,n_jobs=1 )  # IMPORTANT: avoid system overload)

    print("Cross Validation Scores:", scores)
    print("Mean Score:", np.mean(scores))
    print("Std Dev:", np.std(scores))

    return scores