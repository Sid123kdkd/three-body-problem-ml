from pathlib import Path
import argparse
import random
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    PolynomialFeatures,
    StandardScaler,
)

# --- STEP 1: CONFIGURATION ---
SEED = 2026
N_PER_TRAJECTORY = 257
TARGETS = ["x_1", "y_1", "x_2", "y_2", "x_3", "y_3"]
INITIALS = ["x0_1", "y0_1", "x0_2", "y0_2", "x0_3", "y0_3"]
FEATURES = ["t"] + INITIALS
KEEP = ["t", "x0_2", "y0_2"]
TASK2_DEGREE = 2
TASK3_DEGREE = 4
TASK4_K = 17
RIDGE_ALPHA = 1.0


# --- STEP 2: FIX RANDOM SEED ---
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)


# --- STEP 3: FILE MANAGEMENT OF CSV TRAIN & TEST ---
def find_csv(root, names, task):
    for folder in (root / "data" / f"task{task}", root / f"task{task}", root):
        for name in names:
            path = folder / name
            if path.is_file():
                return path
    raise FileNotFoundError(
        f"Could not find {names} for Task {task}. Expected them in "
        f"{root / 'data' / f'task{task}'} or beside main.py."
    )


# --- STEP 4: DATA PREPARATION BUILDING FEATURES, POSITION & CLEAN DATA ---
def prepare_training_data(train, task):
    missing = [c for c in ["t"] + TARGETS if c not in train.columns]
    if missing:
        raise ValueError(f"Training CSV is missing columns: {missing}")
    n = len(train)
    if n % N_PER_TRAJECTORY:
        raise ValueError(
            f"Training row count must be divisible by {N_PER_TRAJECTORY}."
        )

    n_trajectories = n // N_PER_TRAJECTORY
    groups = np.arange(n) // N_PER_TRAJECTORY
    positions = train[TARGETS].to_numpy(dtype=float)
    starts = positions.reshape(n_trajectories, N_PER_TRAJECTORY, 6)[:, 0, :]
    valid_trajectory = (
        np.isfinite(starts).all(axis=1)
        & (np.abs(starts).sum(axis=1) > 0)
    )
    if not valid_trajectory.all():
        print("Dropping invalid trajectories:", int((~valid_trajectory).sum()))

    initial = pd.DataFrame(
        starts, columns=INITIALS
    ).iloc[groups].reset_index(drop=True)

    if task == 4:
        time_frame = pd.DataFrame({
            "t": (np.arange(n) % N_PER_TRAJECTORY) * 10 / 256
        })
    else:
        time_frame = train[["t"]].reset_index(drop=True)

    X = pd.concat([time_frame, initial], axis=1)[FEATURES]
    y = train[TARGETS].reset_index(drop=True)
    valid_rows = valid_trajectory[groups]
    valid_rows &= np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    valid_rows &= np.isfinite(y.to_numpy(dtype=float)).all(axis=1)
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    return X, y


# --- STEP 5: FEATURE CALCULATING DISTANCE BT OBJECTS FOR PHYSICS-BASED TASK 3&4 ---
def physics_features(values):
    points = np.asarray(values, dtype=float).reshape(len(values), 3, 2)
    pairs = [(0, 1), (0, 2), (1, 2)]
    distances = np.stack([
        np.linalg.norm(points[:, i] - points[:, j], axis=1)
        for i, j in pairs
    ], axis=1)
    distances = np.maximum(distances, 1e-6)
    inv_d_sum = (1.0 / distances).sum(axis=1)
    min_d = distances.min(axis=1)
    return np.column_stack([inv_d_sum, min_d])


def make_task3_features():
    """Merges the selected columns and the physics features together."""
    return ColumnTransformer([
        ("keep", "passthrough", KEEP),
        ("physics", FunctionTransformer(physics_features), INITIALS),
    ])


# --- STEP 6: MODEL BUILDER RETURNING PIPELINE MODEL FOR TASKS ---
def make_model(task):
    if task == 1:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ])
    if task == 2:
        return Pipeline([
            ("poly", PolynomialFeatures(
                degree=TASK2_DEGREE, include_bias=False
            )),
            ("scale", StandardScaler()),
            ("regressor", Ridge(alpha=RIDGE_ALPHA, random_state=SEED)),
        ])
    if task == 3:
        return Pipeline([
            ("features", make_task3_features()),
            ("poly", PolynomialFeatures(
                degree=TASK3_DEGREE, include_bias=False
            )),
            ("scale", StandardScaler()),
            ("regressor", Ridge(alpha=RIDGE_ALPHA, random_state=SEED)),
        ])
    if task == 4:
        return Pipeline([
            ("features", make_task3_features()),
            ("scale", StandardScaler()),
            ("knn", KNeighborsRegressor(
                n_neighbors=TASK4_K, n_jobs=-1
            )),
        ])
    raise ValueError("Task must be 1, 2, 3, or 4.")


# --- STEP 7: VALIDATION OF ORDER AND IDs & SAVING OF ALL CSV ---
def save_submission(test, predictions, output_path):
    if "Id" not in test.columns:
        raise ValueError("X_test.csv must contain the Id column.")
    predictions = np.asarray(predictions, dtype=float)
    if predictions.shape != (len(test), len(TARGETS)):
        raise ValueError("Prediction dimensions do not match test data.")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain missing or infinite values.")
    submission = pd.DataFrame(predictions, columns=TARGETS)
    submission.insert(0, "Id", test["Id"].to_numpy())
    if submission.columns.tolist() != ["Id"] + TARGETS:
        raise ValueError("Submission columns are not in required order.")
    if not submission["Id"].equals(test["Id"]):
        raise ValueError("Submission IDs or row order changed unexpectedly.")
    submission.to_csv(output_path, index=False)
    print("Saved submission:", output_path)
    print("Submission shape:", submission.shape)


# --- STEP 8: MAIN EXECUTION LOADS,TRAINS,MODEL,PREDICTS AND SAVES OUTPUT---
def run_task(task):
    root = Path(__file__).resolve().parent
    train_path = find_csv(root, ["X_train.csv", "train.csv"], task)
    test_path = find_csv(root, ["X_test.csv", "test.csv"], task)
    print(f"Task {task} | fixed random seed: {SEED}")
    print("Training file:", train_path)
    print("Test file:", test_path)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print("Training shape:", train.shape, "| test shape:", test.shape)

    X_train, y_train = prepare_training_data(train, task)
    missing = [c for c in FEATURES + ["Id"] if c not in test.columns]
    if missing:
        raise ValueError(f"Test CSV missing required columns: {missing}")
    X_test = test[FEATURES].copy()
    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Test features contain missing or infinite values.")

    model = make_model(task)
    print(f"Fitting Task {task} model on {len(X_train):,} rows...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    save_submission(test, predictions, root / f"task{task}.csv")
    print("Finished successfully.")


def main():
    """To run the tasks 1 2 3 4 ."""
    desc = "Create CSV for Task 1, 2, 3, or 4."
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--task", type=int, choices=[1, 2, 3, 4]
    )
    args = parser.parse_args()
    set_seed()
    tasks = [args.task] if args.task else [1, 2, 3, 4]
    for t in tasks:
        run_task(t)


if __name__ == "__main__":
    main()