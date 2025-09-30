from sklearn.datasets import fetch_california_housing
import numpy as np
from utils import train_test_split, append_ones, metrics
from regression.linear_regression import LinearRegressionInMatrix, LinearRegressionInGradientDescent, LinearRegressionInEMPSO
from sklearn.preprocessing import StandardScaler

housing = fetch_california_housing()
X = housing.data
Y = housing.target
#reshape Y to a column vector
Y = np.array(Y).reshape((len(Y),1))
print("Dataset Size")
print("X:", X.shape, "Y:", Y.shape)
sc=StandardScaler()

split = 0.7
X_train, Y_train, X_test, Y_test = train_test_split(X, Y, split)

print ("TRAINING SET")
print("X_train.shape: ", X_train.shape)
print("Y_train.shape: ", Y_train.shape)

print("TESTING SET")
print("X_test.shape: ", X_test.shape)
print("Y_test.shape: ", Y_test.shape)

#------------------------------------------------------------
print('--------------MLP Matrix--------------')
mlp_matrix = LinearRegressionInMatrix(X_train, Y_train)
mlp_matrix.fit()
Y_pred = mlp_matrix.predict(append_ones(X_test))
print(Y_pred.shape)
print("Coefficients:", mlp_matrix.coeff_)
print("Intercept:", mlp_matrix.intercept_)

mae, rmse, r_square = metrics(Y_pred, Y_test)
print("Mean Absolute Error: ", mae)
print("Root Mean Square Error: ", rmse)
print("R square: ", r_square)

#------------------------------------------------------------
print('--------------MLP GD--------------')
mlp_gd = LinearRegressionInGradientDescent(sc.fit_transform(X_train), Y_train)
mlp_gd.fit(100)
Y_pred = mlp_gd.predict(sc.fit_transform(X_test))
print(Y_pred.shape)
print("Coefficients:", mlp_gd.coeff_)
print("Intercept:", mlp_gd.intercept_)

mae, rmse, r_square = metrics(Y_pred, Y_test)
print("Mean Absolute Error: ", mae)
print("Root Mean Square Error: ", rmse)
print("R square: ", r_square)

#------------------------------------------------------------
print('--------------MLP EMPSO--------------')
mlp_pso = LinearRegressionInEMPSO(sc.fit_transform(X_train), Y_train)
mlp_pso.fit(50)
Y_pred = mlp_pso.predict(append_ones(sc.fit_transform(X_test)))
print(Y_pred.shape)
print("Coefficients:", mlp_pso.coeff_)
print("Intercept:", mlp_pso.intercept_)

mae, rmse, r_square = metrics(Y_pred, Y_test)
print("Mean Absolute Error: ", mae)
print("Root Mean Square Error: ", rmse)
print("R square: ", r_square)
