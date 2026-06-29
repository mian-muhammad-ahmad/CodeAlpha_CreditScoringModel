import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import RocCurveDisplay


def plot_class_distribution(df, results_dir):
    """
    Plot class distribution.
    """

    plt.figure(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="Credit_Risk"
    )

    plt.title("Credit Risk Distribution")
    plt.xlabel("Credit Risk")
    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(results_dir / "class_distribution.png")

    plt.close()


def plot_correlation(df, results_dir):
    """
    Plot correlation heatmap.
    """

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        annot=False
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(results_dir / "correlation_heatmap.png")

    plt.close()


def plot_feature_importance(model, feature_names, results_dir):
    """
    Plot Random Forest feature importance.
    """

    importance = model.feature_importances_

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=importance,
        y=feature_names
    )

    plt.title("Random Forest Feature Importance")

    plt.tight_layout()

    plt.savefig(results_dir / "feature_importance.png")

    plt.close()


def plot_roc_curve(model, X_test, y_test, results_dir):
    """
    Plot ROC curve.
    """

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.title("ROC Curve")

    plt.tight_layout()

    plt.savefig(results_dir / "roc_curve.png")

    plt.close()