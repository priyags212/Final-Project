import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error

# load data
data = pd.read_csv("AAPL.csv")

# convert Date column to date format
data["Date"] = pd.to_datetime(data["Date"])

# sort data by Date
data = data.sort_values("Date")

# regression setup
X = data[["Open", "High", "Low", "Volume"]]
y = data["Close"]

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(random_state=42),
    "SVR": SVR()
}

results = []

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, preds)
    results.append({"Model": name, "MSE": mse})

results_df = pd.DataFrame(results)

print("All Regression Results:")
print(results_df)

# ----------------------------
# FIND BEST REGRESSION MODEL
# ----------------------------
best_model = results_df.loc[results_df["MSE"].idxmin()]

print("\nBest Regression Model:")
print(best_model)

results_df.to_csv("regression_results.csv", index=False)
print("Regression results saved to regression_results.csv")
