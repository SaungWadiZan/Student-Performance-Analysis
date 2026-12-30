
import pandas as pd
import os
import joblib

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

features = [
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

X = df[features].copy()

y = pd.to_numeric(
    df[target],
    errors="coerce"
)

for column in features:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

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

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 5. CREATE MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

# ==========================================
# 6. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# 8. EVALUATE MODEL
# ==========================================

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

print("\n===== MODEL EVALUATION =====")

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(importance)

# ==========================================
# 10. SAVE TRAINED MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/cgpa_model.pkl"
)

joblib.dump(
    features,
    "models/model_features.pkl"
)

print("\nModel saved successfully!")
print("Location: models/cgpa_model.pkl")
