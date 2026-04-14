import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv('Salary_Data.csv')
X = data[["YearsExperience"]]
y = data["Salary"]

model = LinearRegression()
model.fit(X, y)

import .joblib
joblib.dump(model, 'model.pkl')