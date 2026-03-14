import joblib
import os


def save_model(model, model_name, folder="models"):

    if not os.path.exists(folder):
        os.makedirs(folder)

    path = f"{folder}/{model_name}.pkl"

    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path):

    model = joblib.load(path)
    return model