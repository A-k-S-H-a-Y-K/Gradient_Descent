import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from sklearn.preprocessing import StandardScaler

# Download dataset
path = kagglehub.dataset_download("ashydv/advertising-dataset")
print("Path to dataset files:", path)

# Load dataset
data = pd.read_csv(path + "/advertising.csv")

# Features: TV, Radio, Newspaper | Target: Sales
X = data[["TV", "Radio", "Newspaper"]].values
y = data["Sales"].values.reshape(-1, 1)

# ✅ Standardize features (mean=0, std=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Add bias term (intercept)
X_b = np.c_[np.ones((len(X_scaled), 1)), X_scaled]

# Initialize theta (parameters)
theta = np.random.randn(X_b.shape[1], 1)

# Hyperparameters
learning_rate = 0.01   # bigger now because scaling makes convergence smoother
n_iterations = 1000
m = len(X)

# Gradient Descent
for _ in range(n_iterations):
    y_pred = X_b.dot(theta)
    gradients = (2 / m) * X_b.T.dot(y_pred - y)
    theta -= learning_rate * gradients

# Print final parameters
print("Final theta values:", theta.ravel())

# Predictions
y_pred = X_b.dot(theta)

# Plot Actual vs Predicted
plt.figure(figsize=(10, 5))
plt.scatter(y, y_pred, color="purple", alpha=0.6)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Multiple Linear Regression with Gradient Descent (Standardized Features)")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red", linestyle="--", label="Perfect Fit")
plt.legend()
plt.show()

# Calculate Mean Squared Error
mse = np.mean((y - y_pred) ** 2)
print("Mean Squared Error:", mse)
