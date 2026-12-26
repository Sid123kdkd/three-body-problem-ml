# Three-Body Problem ML

This project uses machine learning to predict how three bodies move under gravity.
Given the starting positions of the bodies and a time `t`, the models predict the `x` and `y` position of each body at that time.

> **Note:** The CSV files and the other project files could not be uploaded because they are larger than GitHub's 25 MB browser upload limit. Only the code (`main.py`) and this README are included.

## Tasks and models

The project has four tasks, each with its own model:

| Task | Model | Input features |
|------|-------|----------------|
| 1 | Linear Regression | Time and all starting positions |
| 2 | Ridge Regression with polynomial features (degree 2) | Time and all starting positions |
| 3 | Ridge Regression with polynomial features (degree 4) | Time, starting position of body 2, physics features |
| 4 | K-Nearest Neighbours (k = 17) | Time, starting position of body 2, physics features |

All models scale the features before fitting.

**Physics features** are calculated from the starting distances between the bodies:
- the sum of the inverse distances (1 / distance) over the three pairs
- the smallest distance between any two bodies

## Data (not included in this repository)

The training and test CSV files are not in this repository because of the size limit mentioned above.
To run the code, you need your own copy of these files, arranged like this:

```
three-body-problem-ml/
├── main.py
├── README.md
└── data/
    ├── task1/
    │   ├── X_train.csv
    │   └── X_test.csv
    ├── task2/
    │   ├── X_train.csv
    │   └── X_test.csv
    ├── task3/
    │   ├── X_train.csv
    │   └── X_test.csv
    └── task4/
        ├── X_train.csv
        └── X_test.csv
```

The names `train.csv` and `test.csv` also work.

**Columns needed**
- Training file: `t`, `x_1`, `y_1`, `x_2`, `y_2`, `x_3`, `y_3`
- Test file: `Id`, `t`, `x0_1`, `y0_1`, `x0_2`, `y0_2`, `x0_3`, `y0_3`

Each trajectory in the training file must have exactly 257 rows, in time order.

## How to run

1. Install the libraries:

```
pip install numpy pandas scikit-learn
```

2. Run all four tasks:

```
python main.py
```

Or run only one task, for example Task 3:

```
python main.py --task 3
```

## Output

Each task saves its predictions next to `main.py`, as `task1.csv`, `task2.csv`, `task3.csv` and `task4.csv`.
Each file has the columns `Id`, `x_1`, `y_1`, `x_2`, `y_2`, `x_3`, `y_3`.

## How it works

1. Load the training and test data.
2. Take the first row of each trajectory as the starting positions.
3. Remove invalid trajectories and rows with missing values.
4. Train the model for the chosen task.
5. Predict the positions for the test data.
6. Check the predictions and save them as a CSV file.

The random seed is fixed at 2026 so that results can be reproduced.
