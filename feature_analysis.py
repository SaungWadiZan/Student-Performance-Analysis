
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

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
# 4. TRAIN RANDOM FOREST
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X, y)

# ==========================================
# 5. CALCULATE FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(
    importance_df.to_string(
        index=False,
        formatters={
            "Importance": "{:.4f}".format
        }
    )
)

# ==========================================
# 6. CREATE FEATURE IMPORTANCE CHART
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Student Features")

plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFeature analysis completed!")
print("Chart saved as feature_importance.png")
