
# Day 1: Linear Regression

# Import required libraries
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
# Number of hours studied
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

# Marks obtained
y = np.array([35, 40, 50, 55, 65])

# Create the machine learning model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict marks for 6 hours of study
prediction = model.predict([[6]])

# Display results
print("Linear Regression Model")
print("-----------------------")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predicted marks for 6 hours:", prediction[0])
