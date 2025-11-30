# train_model.py  — decision tree version

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

DATASET_PATH = "focus_dataset_augmented.csv"  # or "focus_dataset.csv"
MODEL_PATH = "focus_model.joblib"


def main():
    df = pd.read_csv(DATASET_PATH)

    feature_cols = [
        "blink_rate",
        "avg_eye_open_ratio",
        "avg_gaze_deviation",
        "face_present_ratio",
        "time_looking_away",
    ]
    X = df[feature_cols].values
    y = df["label"].values  # 0 = focused, 1 = distracted

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 🌳 Decision Tree classifier
    clf = DecisionTreeClassifier(
        max_depth=5,          # limit depth to avoid overfitting
        min_samples_leaf=3,   # each leaf must have at least 3 samples
        random_state=42,
    )

    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    print(f"Test accuracy (Decision Tree): {acc:.3f}")

    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
