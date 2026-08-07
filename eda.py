import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("data/car_data.csv")
print("High price cars:\n", df[df['selling_price'] > 7000000][['name', 'year', 'selling_price']])

# ---- 1. Basic info ----
print("Missing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nSelling price stats:\n", df['selling_price'].describe())

# ---- 2. Distribution of selling price ----
plt.figure(figsize=(8,5))
sns.histplot(df['selling_price'], kde=True, bins=40)
plt.title("Distribution of Selling Price")
plt.xlabel("Selling Price")
plt.savefig("plots/price_distribution.png")
plt.show()

# ---- 3. Price vs Year ----
plt.figure(figsize=(8,5))
sns.scatterplot(x='year', y='selling_price', data=df)
plt.title("Price vs Year")
plt.savefig("plots/price_vs_year.png")
plt.show()

# ---- 4. Price vs KM driven ----
plt.figure(figsize=(8,5))
sns.scatterplot(x='km_driven', y='selling_price', data=df)
plt.title("Price vs KM Driven")
plt.savefig("plots/price_vs_km.png")
plt.show()

# ---- 5. Price by fuel type ----
plt.figure(figsize=(8,5))
sns.boxplot(x='fuel', y='selling_price', data=df)
plt.title("Price by Fuel Type")
plt.savefig("plots/price_by_fuel.png")
plt.show()

# ---- 6. Price by transmission ----
plt.figure(figsize=(8,5))
sns.boxplot(x='transmission', y='selling_price', data=df)
plt.title("Price by Transmission")
plt.savefig("plots/price_by_transmission.png")
plt.show()

# ---- 7. Price by owner type ----
plt.figure(figsize=(10,5))
sns.boxplot(x='owner', y='selling_price', data=df)
plt.title("Price by Owner Type")
plt.xticks(rotation=20)
plt.savefig("plots/price_by_owner.png")
plt.show()

# ---- 8. Correlation Heatmap (core features only, for readability) ----
df_encoded = pd.read_csv("data/car_data_cleaned.csv")

core_cols = ['selling_price_log', 'km_driven', 'car_age', 'model_target_enc',
             'fuel_Diesel', 'fuel_Petrol', 'transmission_Manual', 
             'seller_type_Individual']

plt.figure(figsize=(9, 7))
corr = df_encoded[core_cols].corr()
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Correlation Heatmap (Core Features)")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.show()

