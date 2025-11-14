import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Loading dataset
data = load_breast_cancer()
# Seprating features and target
x = data.data
y = data.target
# Cleaning data
x = x.drop(["mean smoothness", "worst compactness", "mean fractal dimension"])
# printing features and target names
print("Features= ", data.feature_names)
print("Target= ", data.target_names)
# Splitting data and training the model
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
model = LogisticRegression(max_iter=1000)
# Evaluating the model
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy = ", accuracy_score(y_test, y_pred))
print("\n Confusion Matrix = \n", confusion_matrix(y_test, y_pred))
print("\n Classification Report = \n", classification_report(y_test, y_pred))
