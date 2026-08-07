import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("data/car_data.csv")

# ---- 1. Convert 'year' to 'car_age' ----
df['car_age'] = 2026 - df['year']
df.drop('year', axis=1, inplace=True)

# ---- 2. Extract brand from 'name' ----
df['brand'] = df['name'].apply(lambda x: x.split()[0])
df['brand'] = df['brand'].replace({'Land': 'Land Rover'})

# ---- 2b. NEW: Extract model (brand + next 2 words) ----
def extract_model(name):
    parts = name.split()
    if parts[0] == "Land":
        return " ".join(parts[2:4])
    return " ".join(parts[1:3])

df['car_model'] = df['name'].apply(extract_model)

df.drop('name', axis=1, inplace=True)

print("Unique brands:", df['brand'].nunique())
print(df['brand'].value_counts())
print("\nUnique car models:", df['car_model'].nunique())

# ---- 3. Log-transform selling_price ----
df['selling_price_log'] = np.log(df['selling_price'])

# ---- 3b. NEW: Target encode car_model with smoothing ----
# Global average price (our "prior" / fallback for rare models)
global_mean = df['selling_price_log'].mean()

# Average price per model + count of samples per model
model_stats = df.groupby('car_model')['selling_price_log'].agg(['mean', 'count'])

# Smoothing: blend each model's average with the global average,
# weighted by how many samples that model has (more samples = trust it more)
smoothing = 10  # controls how aggressively we pull rare models toward global average
model_stats['smoothed_mean'] = (
    (model_stats['mean'] * model_stats['count']) + (global_mean * smoothing)
) / (model_stats['count'] + smoothing)

# Map each row's car_model to its smoothed average price
df['model_target_enc'] = df['car_model'].map(model_stats['smoothed_mean'])

print("\nSample of model target encoding:")
print(model_stats[['mean', 'count', 'smoothed_mean']].sort_values('count', ascending=False).head(10))

# ---- 4. One-hot encode categorical columns (car_model NOT included - it's target encoded) ----
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Drop the raw car_model text column (we only need the numeric encoded version)
df_encoded.drop('car_model', axis=1, inplace=True)

print("\nShape after encoding:", df_encoded.shape)

# ---- 5. Save cleaned dataset ----
df_encoded.to_csv("data/car_data_cleaned.csv", index=False)
print("\nCleaned data saved to data/car_data_cleaned.csv")

# ---- 6. Save the model_stats table too (needed later for the Streamlit app) ----
import joblib
joblib.dump(model_stats['smoothed_mean'].to_dict(), "model_target_encoding.pkl")
print("Saved model_target_encoding.pkl")