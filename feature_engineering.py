import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("data/car_data.csv")

# ---- 1. Convert 'year' to 'car_age' ----
df['car_age'] = 2026 - df['year']
df.drop('year', axis=1, inplace=True)

# ---- 2. Extract brand from 'name' ----
df['brand'] = df['name'].apply(lambda x: x.split()[0])

# Fix known multi-word brand names
df['brand'] = df['brand'].replace({'Land': 'Land Rover'})

df.drop('name', axis=1, inplace=True)

# Check how many unique brands we have
print("Unique brands:", df['brand'].nunique())
print(df['brand'].value_counts())

# ---- 3. Log-transform selling_price ----
df['selling_price_log'] = np.log(df['selling_price'])

# ---- 4. One-hot encode categorical columns ----
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nShape after encoding:", df_encoded.shape)
print("\nColumns after encoding:")
print(df_encoded.columns.tolist())

# ---- 5. Save cleaned dataset ----
df_encoded.to_csv("data/car_data_cleaned.csv", index=False)
print("\nCleaned data saved to data/car_data_cleaned.csv")