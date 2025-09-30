import numpy as np
import math
import random

def append_ones(X):
   #adding ones to X
   one = np.ones((len(X),1))
   return np.append(one, X, axis=1)

def metrics(Y_Predictions, Y):
    #calculating mean absolute error
    MAE = np.mean(np.abs(Y_Predictions-Y))

    #calculating root mean square error
    MSE = np.square(np.subtract(Y,Y_Predictions)).mean() 
    RMSE = math.sqrt(MSE)

    #calculating r_square
    rss = np.sum(np.square((Y- Y_Predictions)))
    mean = np.mean(Y)
    sst = np.sum(np.square(Y-mean))
    r_square = 1 - (rss/sst)

    return MAE, RMSE, r_square

def train_test_split(X, Y, split):

    #randomly assigning split% rows to training set and rest to test set
    indices = np.array(range(len(X)))
    
    train_size = round(split * len(X))

    random.shuffle(indices)

    train_indices = indices[0:train_size]
    test_indices = indices[train_size:len(X)]

    X_train = X[train_indices, :]
    X_test = X[test_indices, :]
    Y_train = Y[train_indices, :]
    Y_test = Y[test_indices, :]
    
    return X_train,Y_train, X_test, Y_test