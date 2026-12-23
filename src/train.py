"""Train a Decision Tree classifier on the Iris dataset."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def load_data(test_size=0.2, random_state=42):
    """Load the Iris dataset and return a stratified train/test split."""
    iris = load_iris()
    return train_test_split(
        iris.data,
        iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )


def train_model(X_train, y_train, random_state=42):
    """Train and return a Decision Tree classifier."""
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a Decision Tree on the Iris dataset.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of test data")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    iris = load_iris()
    X_train, X_test, y_train, y_test = load_data(
        test_size=args.test_size, random_state=args.random_state
    )
    model = train_model(X_train, y_train, random_state=args.random_state)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Accuracy: {acc:.4f}")

    cm = confusion_matrix(y_test, predictions)
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Iris Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()
