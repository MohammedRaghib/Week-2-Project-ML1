import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# =========================
# 1. Load datasets
# =========================
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# =========================
# 2. Split into features & target
# =========================
X = train_df.drop(columns=["id", "yield"])
y = train_df["yield"]

X_test = test_df.drop(columns=["id"])

# =========================
# 3. Train/Validation Split (80/20)
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. Build pipeline
# =========================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# =========================
# 5. Train on training split
# =========================
pipeline.fit(X_train, y_train)

# =========================
# 6. Predict & evaluate on validation split
# =========================
val_preds = pipeline.predict(X_val)
mae = mean_absolute_error(y_val, val_preds)
print("Validation MAE:", mae)

# =========================
# 7. Retrain on FULL training data
# =========================
pipeline.fit(X, y)

# =========================
# 8. Predict on test set
# =========================
test_preds = pipeline.predict(X_test)

# =========================
# 9. Save submission file
# =========================
submission = pd.DataFrame({
    "id": test_df["id"],
    "yield": test_preds
})

output = "submission2.csv"
submission.to_csv(output, index=False)

print(f"✅ Submission file saved at: {output}")
print(submission.head())