import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Load cleaned data
df = pd.read_csv("data/car_data_cleaned.csv")

# ---- 1. Define features (X) and target (y) ----
# Drop raw selling_price (target leakage) and selling_price_log (our actual target)
X = df.drop(['selling_price', 'selling_price_log'], axis=1)
y = df['selling_price_log']

print("Feature columns:", X.columns.tolist())
print("Number of features:", X.shape[1])

# ---- 2. Train/test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ---- 3. Train models ----
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.01)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    results[name] = {"R2": r2, "RMSE": rmse, "MAE": mae}
    
    print(f"\n{name}:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")

# ---- Predicted vs Actual plot for THIS model ----
    y_test_actual = np.exp(y_test)
    y_pred_actual = np.exp(y_pred)

    plt.figure(figsize=(7,6))
    plt.scatter(y_test_actual, y_pred_actual, alpha=0.5)
    plt.plot([y_test_actual.min(), y_test_actual.max()],
             [y_test_actual.min(), y_test_actual.max()],
             'r--', lw=2)
    plt.xlabel("Actual Selling Price")
    plt.ylabel("Predicted Selling Price")
    plt.title(f"Predicted vs Actual — {name}")
    safe_name = name.replace(" ", "_").lower()
    plt.savefig(f"plots/predicted_vs_actual_{safe_name}.png")
    plt.show()
   
# ---- 4. Compare results ----
print("\n" + "="*50)
print("COMPARISON TABLE")
print("="*50)
results_df = pd.DataFrame(results).T
print(results_df)

# ---- 5. Use best model (Ridge) for detailed evaluation ----
best_model = Ridge(alpha=1.0)
best_model.fit(X_train, y_train)
y_pred_log = best_model.predict(X_test)

# Convert back from log scale to actual rupees
y_test_actual = np.exp(y_test)
y_pred_actual = np.exp(y_pred_log)

# Real-world error in rupees
mae_actual = mean_absolute_error(y_test_actual, y_pred_actual)
print(f"\nMean Absolute Error in actual rupees: Rs. {mae_actual:,.0f}")


# ---- 6. Residual plot ----
residuals = y_test_actual - y_pred_actual
plt.figure(figsize=(8,6))
plt.scatter(y_pred_actual, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Predicted Selling Price")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot (Ridge Regression)")
plt.savefig("plots/residual_plot.png")
plt.show()

# ---- 7. Feature importance (coefficients) ----
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': best_model.coef_
}).sort_values('Coefficient', ascending=False)

print("\nTop 10 features increasing price:")
print(coef_df.head(10))

print("\nTop 10 features decreasing price:")
print(coef_df.tail(10))

joblib.dump(best_model, "car_price_model.pkl")
joblib.dump(X.columns.tolist(), "model_features.pkl")

print("\nModel and feature list saved successfully!")