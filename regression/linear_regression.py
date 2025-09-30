from regression.regression import Regression
from utils import append_ones
import numpy as np
try:
    import torch
    from torchswarm.swarmoptimizer import SwarmOptimizer
    TORCHSWARM_AVAILABLE = True
except ImportError:
    TORCHSWARM_AVAILABLE = False
    print("Warning: torchswarm not available. EMPSO method will be disabled.")

class LinearRegressionInMatrix(Regression):
  def __init__(self, X, Y):
    # Reshape for Matrix method
    X_1 = append_ones(X)
    print("After reshaping")
    print("X:", X_1.shape, "Y:", Y.shape)
    super().__init__(X_1, Y)
    self.intercept_ = 0
    self.coeff_ = []
    self.beta = []
  
  def fit(self):
    X = self.X
    Y = self.Y
    
    # Add regularization to prevent singular matrix issues
    regularization = 1e-6
    XTX = np.dot(X.T, X)
    XTX += regularization * np.eye(XTX.shape[0])
    
    try:
      self.beta = np.dot(np.linalg.inv(XTX), np.dot(X.T, Y))
      self.intercept_ = self.beta[0]
      self.coeff_ = self.beta[1:]
    except np.linalg.LinAlgError:
      # If still singular, use pseudo-inverse
      print("Using pseudo-inverse due to singular matrix")
      self.beta = np.dot(np.linalg.pinv(XTX), np.dot(X.T, Y))
      self.intercept_ = self.beta[0]
      self.coeff_ = self.beta[1:]

  def predict(self, X):
    return np.dot(X, self.beta)

class LinearRegressionInGradientDescent(Regression):
  def __init__(self,  X, Y):
    super().__init__(X, Y)
    self.intercept_ = 0
    self.coeff_ = np.random.randn(X.shape[1])
    self.learning_rate = 0.001

  def loss(self, Y_Predictions, Y):
    return np.square(np.subtract(Y,Y_Predictions)).mean() 
  
  def fit(self, epoch=1000):
    for i in range(epoch):
      dldw = self.dldw()
      self.coeff_ = self.coeff_ - self.learning_rate *dldw  #update weight
      self.intercept_ = self.intercept_ - self.learning_rate * self.dldb()    #update bias

  def predict(self, X):
    y_lst=[]
    for i in range(len(X)):
      y_lst.append(self.coeff_@X[i] + self.intercept_) #dot product btween weight and input
    return np.array(y_lst)
  
  def dldw(self):
    s=0
    n=len(self.Y)
    Y_Predictions = self.predict(self.X)
    for i in range(n):
        s+=-self.X[i]*(self.Y[i]-Y_Predictions[i])
    return (2/n)*s

  # derivative of loss w.r.t bias
  def dldb(self):
    n=len(self.Y)
    s=0
    Y_Predictions = self.predict(self.X)
    for i in range(n):
        s+=-(self.Y[i]-Y_Predictions[i])
    return (2/n) * s

class MSELoss:
  def __init__(self, X, Y):
    self.X = X
    self.Y = Y
  def evaluate(self, x):
    Y_Predictions = np.dot(self.X, x)
    return np.square(np.subtract(self.Y, Y_Predictions)).mean() 

class MAELoss:
  def __init__(self, X, Y):
    self.X = X
    self.Y = Y
  def evaluate(self, x):
    Y_Predictions = np.dot(self.X, x)
    return np.abs(np.subtract(self.Y, Y_Predictions)).mean() 

class LinearRegressionInEMPSO(Regression):
  def __init__(self, X, Y):
    if not TORCHSWARM_AVAILABLE:
      raise ImportError("torchswarm is not available. Please install it to use EMPSO method.")
    
    # Reshape for Matrix method
    X_1 = append_ones(X)
    print("After reshaping")
    print("X:", X_1.shape, "Y:", Y.shape)
    super().__init__(X_1, Y)
    self.intercept_ = 0
    self.coeff_ = []
    self.beta = []
    
    self.loss = MSELoss(X_1, Y)

  def fit(self, epoch=100):
    if not TORCHSWARM_AVAILABLE:
      raise ImportError("torchswarm is not available. Please install it to use EMPSO method.")
    
    empso = SwarmOptimizer(self.X.shape[1], 2000, 
                           swarm_optimizer_type="rotated_exponentially_weighted", max_iterations=epoch, c1=2, c2=2)
    empso.optimize(self.loss)
    result = empso.run(verbosity=False)

    self.beta = result.gbest_position.cpu().detach().numpy()
    self.intercept_ = self.beta[0]
    self.coeff_ = self.beta[1:]

  def predict(self, X):
    return np.dot(X, self.beta)

