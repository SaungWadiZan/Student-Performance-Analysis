
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold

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

# Convert features to numeric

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
# 4. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# ==========================================
# 5. CREATE 5-FOLD CROSS VALIDATION
# ==========================================

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 6. EVALUATE MODEL
# ==========================================

mae_scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="neg_mean_absolute_error"
)

rmse_scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="neg_root_mean_squared_error"
)

r2_scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="r2"
)

# Convert negative error scores to positive

mae_scores = -mae_scores
rmse_scores = -rmse_scores

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n===== 5-FOLD CROSS VALIDATION =====")

for i in range(5):

    print("\nFold", i + 1)

    print("MAE:", round(mae_scores[i], 3))
    print("RMSE:", round(rmse_scores[i], 3))
    print("R2 Score:", round(r2_scores[i], 3))

print("\n===== AVERAGE RESULTS =====")

print("Average MAE:", round(mae_scores.mean(), 3))
print("Average RMSE:", round(rmse_scores.mean(), 3))
print("Average R2 Score:", round(r2_scores.mean(), 3))

print("\nCross-validation completed!")
