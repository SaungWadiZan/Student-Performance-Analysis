
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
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

features = [
    "What was your previous SGPA?",
    "How many hour do you study daily?",
    "Average attendance on class",
    "Current Semester",
    "How many Credit did you have completed?",
    "How many hour do you spent daily on your skill development?"
]

target = "What is your current CGPA?"

X = df[features].copy()

y = pd.to_numeric(
    df[target],
    errors="coerce"
)

# Convert features to numbers

for column in features:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

# ==========================================
# 3. CLEAN DATA
# ==========================================

data = X.copy()

data["CGPA"] = y

data = data.dropna()

X = data[features]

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
# 5. CREATE MODELS
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
}

# ==========================================
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")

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

# ==========================================
# 8. FIND BEST MODEL
# ==========================================

best_model = results_df.loc[
    results_df["MAE"].idxmin()
]

print("\n===== BEST MODEL =====")

print("Model:", best_model["Model"])
print("MAE:", round(best_model["MAE"], 3))
print("RMSE:", round(best_model["RMSE"], 3))
print("R2 Score:", round(best_model["R2 Score"], 3))
