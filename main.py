from src.train import train_models
from src.evaluate import evaluate_models


def main():
    print("=" * 60)
    print("Credit Scoring Model")
    print("=" * 60)

    print("\nStep 1: Training Models...\n")
    train_models()

    print("\nStep 2: Evaluating Models...\n")
    evaluate_models()

    print("\nProject completed successfully!")
    print("Check the 'models/' and 'results/' folders.")


if __name__ == "__main__":
    main()