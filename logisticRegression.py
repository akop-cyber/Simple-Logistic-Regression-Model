#---------------under development---------------------

#NECESSARY IMPORTS
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

#LOADING THE DIABETES DATASET FROM SKLEARN
data = load_diabetes()

#SPLITTING INTO FEATURES AND TARGET
x = data.data
y =  data.target

#ADDING A BIAS COLUMN
x = np.c_[np.ones(x.shape[0]),x]

#PERFORMING THE TRAIN TEST SPLIT
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=20,random_state=42)


#CONFIGURING THE INITIAL SETTINGS 
epoch = 100000
lr = 0.03

#GENERATING THE INITIAL WEIGHTS
w  = np.zeros(x.shape[1])

#--------------------------------------------------------CODING THE MODEL---------------------------------------------------------------------

#THE PREDICTION FUNCTION
def hypothesis(x,w):
    return np.dot(x,w)

#THE LOSS FUNCTION TO KEEP THE TRACK OF LOSS AND VISUALISE THE MODEL LEARNING
def loss(x,w,y):
    m = len(y)
    return (1/(2*m)) * np.sum((hypothesis(x,w)-y)**2)

#MAIN TRAINING FUNCTION 
def gradient(epoch,x,w,y,lr):
    m = len(y)
    loss_history = np.zeros(epoch)
    for i in range (epoch):
        w = w - lr*(1/m)*np.dot(x.T,(hypothesis(x,w)-y))
        loss_history[i] = loss(x,w,y)

    return w, loss_history


#TRAINING THE MODEL
w , loss_history = gradient(epoch,x_train,w,y_train,lr)
print("weights after training: ",w)
print("final loss function: ",loss_history[-1])

#PLOTTING THE LOSS CURVE
plt.plot(range(epoch),loss_history)
plt.title("Loss Curve")
plt.xlabel("epoch/iterations")
plt.ylabel("loss")
plt.show()

#GENERATING THE PREDICTIONS AND CALCULATING THE R2 SCORE
pred = hypothesis(x_test,w)
print("R2 score: ",r2_score(y_test,pred))


#TRAINING THE PREBUILT LINEAR REGRESSION MODEL FROM SKLEARN TO COMPARE WITH THE CODED MODEL
model =  LinearRegression()
model.fit(x_train[:,1:],y_train)
pred_compare = model.predict(x_test[:,1:])

#PRINTING THE R2 SCORE OF SKLEARN MODEL
print("Sklearn Linear regression model R2 score: ",r2_score(y_test,pred_compare))

#PRINTING THE WEIGHTS OF THE CODED LINEAR REGRESSION MODEL
print("My weights:")
print(w)

#PRINTING THE BIAS AND THE WEIGHTS OF THE SKLEARN LINEAR REGRESSION MODEL
print("Sklearn intercept:")
print(model.intercept_)

print("Sklearn coefficients:")
print(model.coef_)
