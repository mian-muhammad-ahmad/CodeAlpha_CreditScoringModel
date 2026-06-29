import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.logger import setup_logger

logger = setup_logger()

from src.preprocess import load_data, prepare_data, split_data
from src.config import MODEL_DIR


def train_models():
    """
    Train multiple machine learning models and save them.
    """

    # Load and prepare data
    df = load_data()
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Dictionary of models
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    for name, model in models.items():

        logger.info(f"Training {name}...")

        model.fit(X_train, y_train)

        joblib.dump(model, MODEL_DIR / f"{name}.pkl")

        logger.info(f"{name} model saved.")

    return X_test, y_test


if __name__ == "__main__":
    train_models()