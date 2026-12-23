# Iris Decision Tree Classifier

Trains a Decision Tree classifier on the Iris dataset, prints test accuracy, and saves a confusion matrix plot to `outputs/confusion_matrix.png`.

## Project structure

```text
.
├── data/
│   └── .gitkeep
├── notebooks/
│   └── iris_model.ipynb
├── src/
│   └── train.py
├── tests/
│   └── test_train.py
├── outputs/
│   └── .gitkeep
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/train.py --test-size 0.2 --random-state 42
```

## Tests

```bash
pytest
```

## Licence

This project is licensed under the MIT Licence. See [LICENSE](LICENSE) for details.
