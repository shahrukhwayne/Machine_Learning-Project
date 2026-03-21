import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#import data
data = pd.read_csv('sonar data.csv', header=None)
x = data.drop(columns=60,axis=1)
y = data[60]
x_train,x_test,y_train,y_test = model_selection.train_test_split(x,y,test_size=0.2,stratify=y,random_state=42)

# Create Logistic Regression model
model = LogisticRegression()

# Train the model on training data
model.fit(x_train, y_train)


# Predict on test data
x_test_pred = model.predict(x_test)

# Calculate test accuracy
print("Test Accuracy:", accuracy_score(x_test_pred, y_test))

# Predict on training data
x_train_pred = model.predict(x_train)

# Calculate training accuracy
print("Training Accuracy:", accuracy_score(x_train_pred, y_train))

# Example input (60 features)
input = np.array([
    0.0286, 0.0453, 0.0277, 0.0174, 0.0384, 0.099, 0.1201, 0.1833, 0.2105,
    0.3039, 0.2988, 0.425, 0.6343, 0.8198, 1, 0.9988, 0.9508, 0.9025,
    0.7234, 0.5122, 0.2074, 0.3985, 0.589, 0.2872, 0.2043, 0.5782,
    0.5389, 0.375, 0.3411, 0.5067, 0.558, 0.4778, 0.3299, 0.2198,
    0.1407, 0.2856, 0.3807, 0.4158, 0.4054, 0.3296, 0.2707, 0.265,
    0.0723, 0.1238, 0.1192, 0.1089, 0.0623, 0.0494, 0.0264, 0.0081,
    0.0104, 0.0045, 0.0014, 0.0038, 0.0013, 0.0089, 0.0057, 0.0027,
    0.0051, 0.0062
])

input = input.reshape(1, -1)

# Make prediction
prediction = model.predict(input)
print("Prediction for given input:", prediction)

# Another input (same values here, just for demonstration)
input1 = np.array([
    0.0286, 0.0453, 0.0277, 0.0174, 0.0384, 0.099, 0.1201, 0.1833, 0.2105,
    0.3039, 0.2988, 0.425, 0.6343, 0.8198, 1, 0.9988, 0.9508, 0.9025,
    0.7234, 0.5122, 0.2074, 0.3985, 0.589, 0.2872, 0.2043, 0.5782,
    0.5389, 0.375, 0.3411, 0.5067, 0.558, 0.4778, 0.3299, 0.2198,
    0.1407, 0.2856, 0.3807, 0.4158, 0.4054, 0.3296, 0.2707, 0.265,
    0.0723, 0.1238, 0.1192, 0.1089, 0.0623, 0.0494, 0.0264, 0.0081,
    0.0104, 0.0045, 0.0014, 0.0038, 0.0013, 0.0089, 0.0057, 0.0027,
    0.0051, 0.0062
])

# Reshape and predict
input1 = input1.reshape(1, -1)
prediction1 = model.predict(input1)
print("Prediction for input1:", prediction1)

# Generate random input with 60 features
input_random = np.random.rand(60)

# Reshape to 2D
input_random = input_random.reshape(1, -1)

# Predict using model
prediction_random = model.predict(input_random)

print("Prediction for random input:", prediction_random)