# 🚗 Car Price Prediction using Machine Learning

An end-to-end Machine Learning project that predicts used car prices using **Linear Regression**, **Ridge Regression**, and **Lasso Regression** — with feature engineering, model comparison, and a dual-mode Streamlit web app for both buyers and sellers.

## 🔗 Live Demo
[Try the live app here](https://car-price-prediction-2cappaketn6pqjdfuomhxhl.streamlit.app)

---

## 🖥️ Demo

### 🏠 Home Page
![Home](plots/home.png)

### 💰 Sell — Estimate Your Car's Value
![Sell](plots/sell.png)

### 🔍 Buy — Good Deal Example
![Buy Good Deal](plots/buy_good_deal.png)

### 🔍 Buy — Overpriced Example
![Buy Overpriced](plots/buy_overpriced.png)

---

## 📌 Overview

This project builds a complete ML pipeline to predict used car selling prices based on features like brand, car age, kilometers driven, fuel type, transmission, seller type, and ownership history.

It includes data cleaning, feature engineering, model training, evaluation using R²/RMSE/MAE, visualization, and a deployed two-mode Streamlit app — structured in a clean, beginner-friendly way with every design decision documented.

---

## 🚀 Features

- ✅ Data loading and exploration
- ✅ Feature Engineering: `year` → `car_age`, brand extraction from car name
- ✅ Log transformation of target variable to fix right-skew
- ✅ One-hot encoding with dummy variable trap avoidance
- ✅ Correlation Heatmap (EDA)
- ✅ Model training: Linear Regression, Ridge Regression, Lasso Regression
- ✅ Model evaluation using R², RMSE, MAE
- ✅ Predicted vs Actual visualization for all 3 models
- ✅ Residual analysis
- ✅ Feature importance / coefficient interpretation
- ✅ Model saving using Joblib
- ✅ Streamlit web app — **Sell mode** (price estimation) and **Buy mode** (deal evaluation)
- ✅ Target encoding for car model (614 unique models) with smoothing to handle sparse categories
- ✅ Cascading Brand → Model dropdown with type-to-search in the app

---

## 🧠 Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas, NumPy | Data manipulation |
| Scikit-learn | ML models & evaluation |
| Matplotlib, Seaborn | Visualization |
| Streamlit | Web app interface |
| Joblib | Model saving/loading |

---

## 📊 Dataset

- Source: Kaggle
- Dataset Name: [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- Description: Contains 4,340 used car listings with 8 original features (name, year, selling_price, km_driven, fuel, seller_type, transmission, owner)

---

## 📂 Project Structure

```
Car-Price-Prediction/
│
├── data/
│   ├── car_data.csv
│   └── car_data_cleaned.csv
│
├── plots/
│   ├── price_distribution.png
│   ├── price_vs_year.png
│   ├── price_vs_km.png
│   ├── price_by_fuel.png
│   ├── price_by_transmission.png
│   ├── price_by_owner.png
│   ├── correlation_heatmap.png
│   ├── predicted_vs_actual_linear_regression.png
│   ├── predicted_vs_actual_ridge_regression.png
│   ├── predicted_vs_actual_lasso_regression.png
│   ├── residual_plot.png
│   ├── background.jpeg
│   ├── home.png
│   ├── sell.png
│   ├── buy_good_deal.png
│   └── buy_overpriced.png
│
├── load_data.py
├── eda.py
├── feature_engineering.py
├── train_model.py
├── app.py
├── car_price_model.pkl
├── model_features.pkl
├── brand_model_map.pkl
├── model_target_encoding.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

---
## ⚙️ How It Works

```
Raw Data → EDA → Feature Engineering → Log Transform → Target Encoding (car model) → One-Hot Encoding → Train/Test Split → Train 3 Models → Evaluate → Select Best → Save → Deploy
```

1. Load dataset from `data/car_data.csv`
2. Explore data — check distributions, outliers, relationships (`eda.py`)
3. Engineer features — `car_age`, `brand`, log-transformed target (`feature_engineering.py`)
4. One-hot encode categorical features, save cleaned dataset
5. Train Linear, Ridge, and Lasso Regression; evaluate using R², RMSE, MAE (`train_model.py`)
6. Select best model (Ridge Regression) and save with Joblib
7. Run `app.py` to launch the Streamlit web app

---


## 📊 Model Performance

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.8297 | 0.3427 | 0.2517 |
| **Ridge Regression** ✅ | **0.8364** | **0.3359** | **0.2474** |
| Lasso Regression | 0.7967 | 0.3744 | 0.2739 |

**Best Model = Ridge Regression** (highest R², lowest RMSE & MAE)

**Mean Absolute Error in real rupees: ₹1,19,923**

---

## 📈 Visualizations

### 🔹 Correlation Heatmap
Shows relationships between core numeric features and log-transformed price.
![Heatmap](plots/correlation_heatmap.png)

### 🔹 Predicted vs Actual — Model Comparison
Points closer to the diagonal red line = better predictions.

**Linear Regression**
![Linear](plots/predicted_vs_actual_linear_regression.png)

**Ridge Regression**
![Ridge](plots/predicted_vs_actual_ridge_regression.png)

**Lasso Regression**
![Lasso](plots/predicted_vs_actual_lasso_regression.png)

### 🔹 Residual Plot (Ridge Regression)
![Residuals](plots/residual_plot.png)

---

## ▶️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/car-price-prediction.git
cd car-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python feature_engineering.py
python train_model.py
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## 💡 Key Insights

- `car_age` has the strongest correlation with price (-0.70) — the single best predictor
- Selling price is right-skewed (mean ₹5.04L vs median ₹3.5L) — required log transformation
- Automatic transmission and Diesel fuel command significant price premiums
- Luxury brands (Jaguar, Land Rover, Mercedes-Benz, BMW, Audi) are the strongest positive price drivers
- Fuel_Diesel and Fuel_Petrol showed -0.97 correlation — confirms importance of `drop_first=True` in one-hot encoding to avoid multicollinearity
- Ridge Regression outperformed plain Linear Regression by better handling correlated brand features
- Lasso underperformed, likely over-penalizing genuinely useful brand-related features
- `model_target_enc` showed the strongest correlation with price (0.83) — even exceeding `car_age` (-0.70), confirming that model-level pricing information captures signal that brand alone misses
- Adding target-encoded car model as a feature improved R² from 0.776 to 0.836 (~8% relative improvement) and reduced MAE by ~₹22,000

---

## ⚠️ Limitations

- Reduced prediction reliability for rare/luxury brands with very few training samples (e.g., Kia, Daewoo had only 1 sample each)
- Heteroscedasticity observed — model accuracy decreases for higher-priced cars
- Linear regression cannot fully capture the non-linear depreciation pattern seen in Price vs KM Driven

---

## 🔮 Future Improvements

- [ ] Hyperparameter tuning via GridSearchCV for Ridge/Lasso alpha values
- [ ] Try tree-based models (Random Forest, XGBoost) for the high-price segment
- [ ] Collect more luxury brand samples to improve rare-brand predictions
- [ ] Deploy app online (Streamlit Community Cloud)

---

## 👩‍💻 Author

**Khushi Chandak**

---

⭐ If you found this useful, give it a star on GitHub!