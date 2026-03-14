from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

def tune_random_forest(model, X_train, y_train):

    param_dist = {
        "n_estimators": randint(100, 200),   
        "max_depth": [None, 10, 20],
        "min_samples_split": randint(2, 6),
        "min_samples_leaf": randint(1, 3)
    }

    random_search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=10,       
        cv=3,
        scoring="f1",
        n_jobs=1,         
        random_state=42,
        verbose=1
    )

    random_search.fit(X_train, y_train)

    print("Best Parameters:", random_search.best_params_)
    print("Best Score:", random_search.best_score_)

    return random_search.best_estimator_