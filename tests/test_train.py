import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import load_data, train_model


def test_load_data_shape():
    X, y = load_data()
    assert X.shape == (150, 4)
    assert len(y) == 150


def test_train_model_accuracy_and_confusion_matrix():
    X, y = load_data()
    model, accuracy, confusion = train_model(X, y)
    assert model is not None
    assert accuracy > 0.8
    assert confusion.shape == (3, 3)
