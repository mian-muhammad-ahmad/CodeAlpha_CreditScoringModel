import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATASET_PATH


def load_data():
    """
    Load the German Credit dataset.
    """
    df = pd.read_csv(DATASET_PATH)
    return df


def inspect_data(df):
    """
    Display basic information about the dataset.
    """
    print("=" * 50)
    print("Dataset Shape")
    print(df.shape)

    print("\nColumns")
    print(df.columns.tolist())

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Rows")
    print(df.duplicated().sum())


def prepare_data(df):
    """
    Split features and target.
    """

    X = df.drop("Credit_Risk", axis=1)
    y = df["Credit_Risk"]

    return X, y


def split_data(X, y):
    """
    Split dataset into training and testing sets.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    df = load_data()

    inspect_data(df)

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("\nTraining samples :", len(X_train))
    print("Testing samples  :", len(X_test))
