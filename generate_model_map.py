import pandas as pd
import joblib

df = pd.read_csv("data/car_data.csv")

def extract_brand(name):
    return name.split()[0]

def extract_model(name):
    parts = name.split()
    if parts[0] == "Land":
        return " ".join(parts[2:4])
    return " ".join(parts[1:3])

df['brand'] = df['name'].apply(extract_brand)
df['brand'] = df['brand'].replace({'Land': 'Land Rover'})
df['model'] = df['name'].apply(extract_model)

brand_model_map = (
    df.groupby('brand')['model']
    .unique()
    .apply(lambda x: sorted(set(x)))
    .to_dict()
)

joblib.dump(brand_model_map, "brand_model_map.pkl")
print("Saved brand_model_map.pkl")
print("Example — Maruti models:", brand_model_map.get("Maruti", [])[:10])