import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data.csv")
flower = pd.DataFrame(df.data, columns = df.feature_names)
print(flower.head())
flower["species"] = df.target
X= flower[["sepal_length","sepal_width"]]
Y= flower["species"]
from sklearn.model_selection import train_test_split
X_train, X_Test, Y_Train, Y_Test = train_test_split(X,Y, test_size=.2, random_state=5)

from sklearn.linear_model import LinearRegression
lin_model = LinearRegression()
lin_model.fit(X_train, Y_Train)

from sklearn.metrics import mean_squared_error
Y_test_predict = lin_model.predict(X_Test)

rmse_lin_model = (np.sqrt(mean_squared_error(Y_test_predict)))
print("THe RMSE in cae of multivariable regression is ", rmse_lin_model)

from sklearn.preprocessing import PolynomialFeatures
poly_feature = PolynomialFeatures(degree = 2)
X_train_poly = poly_feature.fit_transform(X_train)
poly_model = LinearRegression()
poly_model.fit(X_train_poly,Y_Train)
X_test_poly = poly_feature.fit_transform(X_Test)
Y_test_predict_poly = poly_model.predcit(X_test_poly)
rmse_poly_model = np.sqrt(mean_squared_error(Y_Test,Y_test_predict_poly))
print("The RMSE in case of multivariable regression is ", rmse_poly_model)