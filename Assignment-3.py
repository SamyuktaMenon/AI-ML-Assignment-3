import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("Position_Salaries.csv")

print(df.head())
print("\nInput Feature: Level")
print("Target Variable: Salary")

print("\nDataset Information:")
df.info()

print("\nSummary Statistics:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

X = df[["Level"]]
y = df["Salary"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

poly = PolynomialFeatures(degree=3)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)

print("\nPredicted Salaries:")
print(y_pred)

print("\nActual Salaries:")
print(y_test.values)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


X_grid = np.arange(
    X["Level"].min(),
    X["Level"].max() + 0.1,
    0.1
).reshape(-1, 1)

X_grid_df = pd.DataFrame(X_grid, columns=["Level"])
y_curve = model.predict(poly.transform(X_grid_df))

plt.scatter(X["Level"], y, label="Actual Salary")
plt.plot(X_grid, y_curve, label="Polynomial Regression")

plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.title("Salary Prediction using Polynomial Regression")
plt.legend()
plt.show()