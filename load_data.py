import pandas as pd

try:
    df = pd.read_csv("data/car_data.csv")
    print("File loaded successfully!")
    print("Shape of dataset:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
except Exception as e:
    print("ERROR:", e)

input("\nPress Enter to exit...")