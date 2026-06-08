#NECESSARY IMPORTS
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, recall_score, roc_auc_score
import math

#LOADING THE BREAST CANCER DATASET FROM SKLEARN
data = fetch_openml(
    name="ionosphere",
    version=1,
    as_frame=False
)

#SPLITTING INTO FEATURES AND TARGET
x = data.data
y =  data.target
y = (y == "g").astype(int)
x = pd.DataFrame(x)
x = pd.get_dummies(x)
x = x.to_numpy()

#ADDING A BIAS COLUMN
x = np.c_[np.ones(x.shape[0]),x]

#PERFORMING THE TRAIN TEST SPLIT
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

#SCALING THE DATA
scaler = StandardScaler()
x_train[:,1:] = scaler.fit_transform(x_train[:,1:])
x_test[:,1:] = scaler.transform(x_test[:,1:])

#CONFIGURING THE INITIAL SETTINGS 
epoch = 200000
lr = 0.04

#GENERATING THE INITIAL WEIGHTS
w  = np.zeros(x.shape[1])

#--------------------------------------------------------CODING THE MODEL---------------------------------------------------------------------

#THE PREDICTION FUNCTION
def hypothesis(x,w):
    z = np.dot(x,w)
    return 1/(1 + np.exp(-z))


#THE LOSS FUNCTION TO KEEP THE TRACK OF LOSS AND VISUALISE THE MODEL LEARNING
def loss(x,w,y):
    m = len(y)
    h = hypothesis(x,w)
    return -1/m * np.sum(y * np.log(h) + (1 - y)*np.log(1-h))

#MAIN TRAINING FUNCTION 
def gradient(epoch,x,w,y,lr):
    m = len(y)
    loss_history = np.zeros(epoch)
    for i in range (epoch):
        w = w - lr*(1/m)*np.dot(x.T,(hypothesis(x,w)-y))
        loss_history[i] = loss(x,w,y)

    return w, loss_history
    
#------------------------------------------------------------TRAINING THE MODEL------------------------------------
w , loss_history = gradient(epoch,x_train,w,y_train,lr)
print("weights after training: ",w)
print("final loss function: ",loss_history[-1])

#PLOTTING THE LOSS CURVE
plt.plot(range(epoch),loss_history)
plt.title("Loss Curve")
plt.xlabel("epoch/iterations")
plt.ylabel("loss")
plt.show()

#GENERATING THE PREDICTIONS AND CALCULATING THE ROC_AUC SCORE
prob = hypothesis(x_test,w)
pred = (prob >= 0.5).astype(int)

#PLOTTING THE ROC CURVE
thresholds = np.linspace(0,1,100)
tpr_list = []
fpr_list = []

for threshold in thresholds:
    predict = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test,predict).ravel()
    tpr = tp / (tp + fn)
    fpr = fp/(fp+tn)
    tpr_list.append(tpr)
    fpr_list.append(fpr)

plt.plot(fpr_list,tpr_list)
plt.title("ROC Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")

#MODELS AUC SCORE
auc = roc_auc_score(y_test, prob)
print(auc)

#TRAINING THE PREBUILT LOGISTIC REGRESSION MODEL FROM SKLEARN TO COMPARE WITH THE CODED MODEL
model =  LogisticRegression(max_iter=100000, penalty=None)
model.fit(x_train[:,1:],y_train)
pred_compare = model.predict_proba(x_test[:,1:])

#PRINTING THE ROC_AUC SCORE OF SKLEARN MODEL
print("Sklearn Logistic regression model ROC_AUC score: ",roc_auc_score(y_test,pred_compare[:,1]))

#PRINTING THE WEIGHTS OF THE CODED LOGISTIC REGRESSION MODEL
print("My weights:")
print(w)

#PRINTING THE BIAS AND THE WEIGHTS OF THE SKLEARN LOGISTIC REGRESSION MODEL
print("Sklearn intercept:")
print(model.intercept_)

print("Sklearn coefficients:")
print(model.coef_)
