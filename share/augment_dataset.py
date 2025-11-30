import numpy as np
import pandas as pd

INPUT_PATH = "focus_dataset.csv"
OUTPUT_PATH = "focus_dataset_augmented.csv"


def augment_df(df, n_copies_per_row=1, noise_scale=0.08, random_state=42):
    """
    n_copies_per_row: how many synthetic samples to create per original row
    noise_scale: how strong the random noise is (fraction of feature range)
    """
    rng = np.random.RandomState(random_state)

    feature_cols = [
        "blink_rate",
        "avg_eye_open_ratio",
        "avg_gaze_deviation",
        "face_present_ratio",
        "time_looking_away",
    ]

    mins = df[feature_cols].min()
    maxs = df[feature_cols].max()
    ranges = maxs - mins

    augmented_rows = []

    for _, row in df.iterrows():
        for _ in range(n_copies_per_row):
            new = row.copy()

            # Gaussian noise scaled by feature range
            noise = rng.normal(loc=0.0, scale=noise_scale, size=len(feature_cols))
            noise = noise * ranges.values

            new[feature_cols] = new[feature_cols] + noise

            # Clip to sensible ranges
            for col in feature_cols:
                if col == "face_present_ratio":
                    # probability-like → 0..1
                    new[col] = float(np.clip(new[col], 0.0, 1.0))
                elif col == "time_looking_away":
                    new[col] = float(np.clip(new[col], 0.0, maxs[col]))
                elif col == "blink_rate":
                    new[col] = float(np.clip(new[col], 0.0, maxs[col]))
                else:
                    # keep within original observed range
                    new[col] = float(np.clip(new[col], mins[col], maxs[col]))

            augmented_rows.append(new)

    df_aug = pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
    return df_aug


def main():
    # Read your original dataset (with header)
    df = pd.read_csv(INPUT_PATH)

    print("Original shape:", df.shape)

    # Create 1 synthetic copy per row (dataset size x2).
    # You can change n_copies_per_row to 2 or 3 for more.
    # 10× total: original + 9 synthetic copies per row
    df_aug = augment_df(df, n_copies_per_row=3, noise_scale=0.08)

    print("Augmented shape:", df_aug.shape)

    df_aug.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved augmented dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
