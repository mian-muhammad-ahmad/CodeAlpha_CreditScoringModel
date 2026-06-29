import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.logger import setup_logger

logger = setup_logger()

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.visualize import (
    plot_class_distribution,
    plot_correlation,
    plot_feature_importance,
    plot_roc_curve
)

from src.preprocess import load_data, prepare_data, split_data
from src.config import MODEL_DIR, RESULTS_DIR


def evaluate_models():

    # Load data
    df = load_data()
    plot_class_distribution(df, RESULTS_DIR)
    plot_correlation(df, RESULTS_DIR)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    metrics = []

    best_accuracy = 0
    best_model = None
    best_model_name = ""

    model_names = [
        "logistic_regression",
        "decision_tree",
        "random_forest"
    ]

    for name in model_names:

        logger.info(f"Evaluating {name}...")

        model = joblib.load(MODEL_DIR / f"{name}.pkl")

        y_pred = model.predict(X_test)

        if name == "random_forest":
            plot_feature_importance(
                model,
                X.columns,
                RESULTS_DIR
            )

            plot_roc_curve(
                model,
                X_test,
                y_test,
                RESULTS_DIR
            )

        accuracy = accuracy_score(y_test, y_pred)

        # Keep track of the best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        try:
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except:
            roc_auc = "N/A"

        metrics.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        })

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm
        )

        disp.plot(cmap="Blues")

        plt.title(f"Confusion Matrix - {name}")

        plt.savefig(
            RESULTS_DIR / f"{name}_confusion_matrix.png"
        )

        plt.close()

    # Save the best model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.pkl"
    )

    logger.info(
        f"Best Model: {best_model_name} "
        f"(Accuracy: {best_accuracy:.4f})"
    )

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        RESULTS_DIR / "metrics.csv",
        index=False
    )

    print("\nEvaluation Complete!\n")
    logger.info("\n%s", metrics_df)


if __name__ == "__main__":
    evaluate_models()
