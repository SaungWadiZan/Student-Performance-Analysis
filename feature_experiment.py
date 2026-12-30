
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_excel(
    "data/Students_Performance_data_set.xlsx"
)

# ==========================================
# 2. SELECT FEATURES
# ==========================================

all_features = [
    "What was your previous SGPA?",
    "How many hour do you study daily?",
    "Average attendance on class",
    "Current Semester",
    "How many Credit did you have completed?",
    "How many hour do you spent daily on your skill development?"
]

target = "What is your current CGPA?"

# ==========================================
# 3. PREPARE DATA
# ==========================================

X = df[all_features].copy()

y = pd.to_numeric(
    df[target],
    errors="coerce"
)

for column in all_features:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

data = X.copy()

data["CGPA"] = y

data = data.dropna()

X = data[all_features]

y = data["CGPA"]

print("Total usable records:", len(data))

# ==========================================
# 4. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# 5. DEFINE EXPERIMENTS
# ==========================================

experiments = {
    "All Features": all_features,

    "Without Previous SGPA": [
        "How many hour do you study daily?",
        "Average attendance on class",
        "Current Semester",
        "How many Credit did you have completed?",
        "How many hour do you spent daily on your skill development?"
    ]
}

results = []

# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

for experiment_name, selected_features in experiments.items():

    X_train_selected = X_train[selected_features]

    X_test_selected = X_test[selected_features]

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    model.fit(
        X_train_selected,
        y_train
    )

    predictions = model.predict(
        X_test_selected
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Experiment": experiment_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n===== FEATURE EXPERIMENT RESULTS =====")

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format,
            "R2 Score": "{:.3f}".format
        }
    )
)

print("\nFeature experiment completed!")
