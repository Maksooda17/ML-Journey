
# Day 2: Linear Regression Visualization

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Training data
# Number of hours studied
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

# Marks obtained
y = np.array([35, 40, 50, 55, 65])

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Predict marks
predictions = model.predict(X)

# Predict marks for 6 hours
new_prediction = model.predict([[6]])

# Display prediction
print("Linear Regression Visualization")
print("--------------------------------")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predicted marks for 6 hours:", new_prediction[0])

# Create the graph
plt.scatter(X, y, color="blue", label="Actual Marks")

plt.plot(X, predictions, color="red", label="Regression Line")

plt.scatter(6, new_prediction[0], color="green",
            label="Predicted Mark for 6 Hours")

# Add graph details
plt.title("Study Hours vs Student Marks")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Obtained")
plt.legend()
plt.grid(True)

# Save the graph
plt.savefig("linear_regression_graph.png")

# Display the graph
plt.show()
