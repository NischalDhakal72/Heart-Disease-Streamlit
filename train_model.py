import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def load_data():
    return pd.read_csv("heart_cleaned.csv")


def split_data(df):
    X = df.drop("target", axis=1)
    y = df["target"]

    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_logistic(X_train, y_train):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    params = {
        "model__C": [0.01, 0.1, 1, 10],
        "model__solver": ["liblinear"]
    }

    grid = GridSearchCV(pipe, params, cv=5)
    grid.fit(X_train, y_train)
    return grid.best_estimator_


def train_knn(X_train, y_train):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])

    params = {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"]
    }

    grid = GridSearchCV(pipe, params, cv=5)
    grid.fit(X_train, y_train)
    return grid.best_estimator_


def train_svc(X_train, y_train):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True))
    ])

    params = {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"]
    }

    grid = GridSearchCV(pipe, params, cv=5)
    grid.fit(X_train, y_train)
    return grid.best_estimator_


def evaluate_models(models, X_test, y_test):
    results = {}

    for name, model in models.items():
        accuracy = model.score(X_test, y_test)
        results[name] = round(accuracy, 2)

    return results


def save_models(models):
    joblib.dump(models["Logistic Regression"], "logistic_model.pkl")
    joblib.dump(models["KNN"], "knn_model.pkl")
    joblib.dump(models["SVC"], "svc_model.pkl")
    print("\nModels saved successfully")


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    logistic_model = train_logistic(X_train, y_train)
    knn_model = train_knn(X_train, y_train)
    svc_model = train_svc(X_train, y_train)

    models = {
        "Logistic Regression": logistic_model,
        "KNN": knn_model,
        "SVC": svc_model
    }

    results = evaluate_models(models, X_test, y_test)

    print("\nModel Accuracy:")
    for model_name, accuracy in results.items():
        print(f"{model_name}: {accuracy}")

    save_models(models)


if __name__ == "__main__":
    main()
