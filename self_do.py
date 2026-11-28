import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_log_error

projects_data = pd.read_csv("./train.csv")

y = projects_data.hours_spent

project_features = [
    "commit_cadence",
    "lines_added_total",
    "lines_deleted_total",
    "churn_ratio",
    "median_lines_per_commit",
    "lines_of_code",
    "readme_word_count",
]


X = projects_data[project_features]

cadence_map = {"sporadic": 1, "daily": 2, "frequent": 3}
X["commit_cadence"] = X["commit_cadence"].map(cadence_map).fillna(0)

X = X.fillna(-1)

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

for leaves in [5, 15, 30, 50, 100, 250, 500]:
    model = DecisionTreeRegressor(max_leaf_nodes=leaves, random_state=1)
    model.fit(train_X, train_y)
    preds = model.predict(val_X)
    rmsle = root_mean_squared_log_error(val_y, preds)
    mae = mean_absolute_error(val_y, preds)
    print(f"max_leaf_nodes: {leaves:<4}  -->  RMSLE: {rmsle:.4f}", f"MAE: {mae:.2f}")

aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa