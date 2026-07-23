# Salary Prediction using Polynomial Regression

## Objective

The objective of this project is to develop a Polynomial Regression model to predict employee salaries based on their position level. Since the relationship between position level and salary is non-linear, a degree-3 polynomial regression model is used.

## Dataset

Position Salaries Dataset

Kaggle Dataset:
https://www.kaggle.com/datasets/akram24/position-salaries

The dataset contains the following columns:
- Position
- Level
- Salary

The `Level` column is used as the input feature and `Salary` as the target variable.

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Methodology

1. Loaded and explored the dataset using Pandas.
2. Checked the dataset for missing values.
3. Selected Position Level as the input feature and Salary as the target variable.
4. Split the dataset into 80% training data and 20% testing data.
5. Generated polynomial features with degree 3.
6. Trained a Polynomial Regression model.
7. Predicted salaries for the test dataset.
8. Evaluated the model using MAE, MSE, and R2 Score.
9. Visualized the original data and Polynomial Regression curve.

## Results

The model produced the following approximate results:

- MAE: 70,635.25
- MSE: 6,263,853,282.86
- R2 Score: 0.8763

The R2 score indicates that the model explains approximately 87.6% of the variation in the test salaries.

## Conclusion

The Polynomial Regression model was developed to predict employee salaries based on their position levels. A degree-3 polynomial was used to capture the non-linear relationship between position level and salary. The model achieved an R2 score of approximately 0.876 on the test data, indicating that it was able to explain a large portion of the variation in salaries. Unlike Linear Regression, which fits a straight line to the data, Polynomial Regression can model curved and more complex relationships. This makes it more suitable for this dataset because salaries do not increase at a constant rate with position level. One major advantage of Polynomial Regression is its ability to capture the rapid increase in salary observed at higher position levels, resulting in a better representation of the salary trend.