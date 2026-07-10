import numpy as np
import matplotlib.pyplot as plt
import sklearn
import sklearn.datasets
import sklearn.linear_model
import os
from sklearn import svm
os.chdir(r"C:\all\Course Slides\Text Analytics and Generative AI\2026spring\07 deep learning")
from data_util import plot_decision_boundary,sigmoid, load_planar_dataset, load_extra_datasets

# load the dataset
X, Y = load_planar_dataset()
# X is a 2 by m matrix, each column is a training example, two rows means that each training example has 2 features, x and y
# Y is a 1 by m matrix, showing the class of each training example
plt.scatter(X[0, :], X[1, :], c=Y[0,:], s=40, cmap=plt.cm.Spectral) # cmap is to define a color map that is easy to see, s parameter is to define the size of the plotted points
plt.show()

# the shape of the dataset and the size of training example
shape_X = np.shape(X)
shape_Y = np.shape(Y)
m = np.shape(Y)[1]
print ('The shape of X is: ' + str(shape_X))
print ('The shape of Y is: ' + str(shape_Y))
print ('I have m = %d training examples!' % (m))

# simple logistic regression 
clf = sklearn.linear_model.LogisticRegression()
clf.fit(X.T, Y.T)
plot_decision_boundary(lambda x: clf.predict(x), X, Y[0,:])
plt.title("Logistic Regression")
plt.show()

# SVM classifier
clf = svm.SVC() # radial basis kernel is the default
clf.fit(X.T, Y.T)
plot_decision_boundary(lambda x: clf.predict(x), X, Y[0,:])
plt.title("SVM")
plt.show()

'''
Interpretation: The dataset is not linearly separable, so logistic regression doesn't perform well. Hopefully a neural network will do better. Let's try this now!
'''

'''
Reminder: The general methodology to build a Neural Network is to:

1. Define the neural network structure ( # of input units,  # of hidden units, etc). 
2. Initialize the model's parameters
3. Loop:
    - Implement forward propagation
    - Compute loss
    - Implement backward propagation to get the gradients
    - Update parameters (gradient descent)
In practice, you'll often build helper functions to compute steps 1-3, then merge them into one function called nn_model(). Once you've built nn_model() and learned the right parameters, you can make predictions on new data.
'''

# define layer size
def layer_sizes(X, Y):
    """
    Arguments:
    X -- input dataset of shape (input size, number of examples)
    Y -- labels of shape (output size, number of examples)
    
    Returns:
    n_x -- the size of the input layer
    n_h -- the size of the hidden layer (set this to 4)
    n_y -- the size of the output layer
    """
    n_x = np.shape(X)[0] 
    n_h = 4
    n_y = np.shape(Y)[0]      
    return (n_x, n_h, n_y)

# initialize parameters
def initialize_parameters(n_x, n_h, n_y):
    """
    You will initialize the weights matrices with random values.
    Use: np.random.randn(a,b) * 0.01 to randomly initialize a matrix of shape (a,b).
    You will initialize the bias vectors as zeros.
    Use: np.zeros((a,b)) to initialize a matrix of shape (a,b) with zeros.
    
    Argument:
    n_x -- size of the input layer
    n_h -- size of the hidden layer
    n_y -- size of the output layer
    
    Returns:
    params -- python dictionary containing your parameters:
                    W1 -- weight matrix of shape (n_h, n_x)
                    b1 -- bias vector of shape (n_h, 1)
                    W2 -- weight matrix of shape (n_y, n_h)
                    b2 -- bias vector of shape (n_y, 1)
    """
    
    np.random.seed(2)
    
    W1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros((n_h, 1))
    W2 = np.random.randn(n_y, n_h) * 0.01
    b2 = np.zeros((n_y, 1))    

    parameters = {"W1": W1,
                  "b1": b1,
                  "W2": W2,
                  "b2": b2}
    
    return parameters

# forward propagation
def forward_propagation(X, parameters):
    """
    Argument:
    X -- input data of size (n_x, m)
    parameters -- python dictionary containing your parameters (output of initialization function)
    
    Returns:
    A2 -- The sigmoid output of the second activation
    cache -- a dictionary containing "Z1", "A1", "Z2" and "A2"
    """
    # Retrieve each parameter from the dictionary "parameters"
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]    
    
    # Implement Forward Propagation to calculate A2 (probabilities)
    Z1 = W1@X+b1 # W1 is (n_h, n_x), X is (n_x, m), so Z1 is (n_h, m)
    A1 = np.tanh(Z1) # element wise, A1 is (n_h, m)
    Z2 = W2@A1+b2 # W2 is (n_y, n_h), A1 is (n_h, m), so Z2 is (n_y, m)
    A2 = sigmoid(Z2) # element wise, (n_y,m), note that n_y=1 so we can use sigmoid activiation
    
    A2.reshape((1, X.shape[1])) # make sure A2 is (n_y,m), because n_y = 1, previously this is a rank 1 array
    
    cache = {"Z1": Z1,
             "A1": A1,
             "Z2": Z2,
             "A2": A2}
    
    return A2, cache

# compute cost
# to compute cost use logprobs = np.multiply(np.log(A2),Y)+np.multiply(np.log(1-A2),(1-Y)), cost = - np.sum(logprobs)/m 
# or, logprob=np.dot(Y,np.log(A2).T)+np.dot(1-Y,np.log(1-A2).T), cost=-np.sum(logprob)/m
# If you use np.multiply followed by np.sum the end result will be a type float, whereas if you use np.dot, the result will be a 2D numpy array.
# You can use np.squeeze() to remove redundant dimensions (in the case of single float, this will be reduced to a zero-dimension array).

def compute_cost(A2, Y):
    """
    Computes the cross-entropy cost
    
    Arguments:
    A2 -- The sigmoid output of the second activation, of shape (1, number of examples)
    Y -- "true" labels vector of shape (1, number of examples)

    Returns:
    cost -- cross-entropy cost given equation (13)
    
    """
    
    m = Y.shape[1] # number of examples

    # Compute the cross-entropy cost
    logprobs = np.log(A2)@Y.T+np.log(1-A2)@(1-Y).T
    cost = - 1/m*np.sum(logprobs)   
    
    cost = float(np.squeeze(cost))  # makes sure cost is the dimension we expect. 
                                    # E.g., turns [[17]] into 17
    return cost

# backpropagation
def backward_propagation(parameters, cache, X, Y):
    """
    Implement the backward propagation using the instructions above.
    
    Arguments:
    parameters -- python dictionary containing our parameters 
    cache -- a dictionary containing "Z1", "A1", "Z2" and "A2".
    X -- input data of shape (2, number of examples)
    Y -- "true" labels vector of shape (1, number of examples)
    
    Returns:
    grads -- python dictionary containing your gradients with respect to different parameters
    """
    m = X.shape[1]
    
    # First, retrieve W1 and W2 from the dictionary "parameters".
    
    W1 = parameters["W1"]
    W2 = parameters["W2"]    
        
    # Retrieve also A1 and A2 from dictionary "cache".
    A1 = cache["A1"]
    A2 = cache["A2"]    
    
    # Backward propagation: calculate dW1, db1, dW2, db2. 
    dZ2 = A2-Y # (1,m), we are training on all m training example in one shot, called batch gradient decent
    
    '''
    why dZ2 = A2 - Y?
    dZ2 = dcost/dZ2 = dcost/dA2 * dA2/dZ2 (by chain rule)
    
    cost = - Yln(A2) - (1-Y)(ln(1-A2))
    dcost/dA2 = - Y/A2 + (1-Y)/(1-A2)
    
    A2 = sigmoid(Z2)
    dA2/dZ2 = A2(1-A2)
    
    so that:
    dZ2 = dcost/dZ2 = dcost/dA2 * dA2/dZ2 = A2 - Y
    '''
    
    dW2 = 1/m*dZ2@A1.T # A1 is (n_h, m), dZ2@A1.T is then (1,m)@(m,n_h)=(1,n_h)
    
    '''
    W2 is (n_y, n_h), so that dW2 should also be (n_y, n_h). In here n_y = 1
    dZ2 is (n_y,m)
    A1 is (n_h, m)
    
    because W2 @ A1 + b2 = Z2 <=> (n_y, n_h) @ (n_h, m) + (n_y, 1) = (n_y, m), note about the broadcasting for b2
    so that dW2 = dZ2 * dZ2/dW2, due to chain rule
    
    dZ2/dW2 = A1.T
    therefore dW2 = dZ2 * dZ2/dW2 = dZ2 @ A1.T <=> (n_y,m)@(m,n_h)=(n_y,n_h), matching the expected dW2 shape. 
    Note that this quantity is aggretated over m training examples, so we need to divide by m to get the average
    '''
    
    db2 = 1/m*np.sum(dZ2, axis=1, keepdims=True) # (1,1) since we are doing batch gradient decent, we need to average over m.
    
    '''
    because W2 @ A1 + b2 = Z2
    so that db2 = dZ2 * dZ2/db2, due to chain rule
    dZ2/db2 = 1
    therefore db2 = dZ2 <=> (n_y,m)
    We then need to aggregate over the m training examples then divide by m to get the average
    '''
    
    dZ1 = W2.T@dZ2*(1 - np.power(A1, 2)) # W2.T is (n_h,1), dZ2 is (1,m), so W2.T@dZ2 is (n_h,m) 
                                            # a=g(z), if g is tanh,then g'(z)=1-a^2, note that np.power is element wise, 
                                            # so (1 - np.power(A1, 2)) is also (n_h,m) 
                                            
    '''
    because W2 @ A1 + b2 = Z2, and A1 = tanh(Z1)
    dZ1 = dA1 * dA1/dZ1, here dA1 is upstream gradient, and dA1/dZ1 is local gradient
    dA1 = W2.T@dZ2 <=> (n_h,n_y) @ (n_y,m) = (n_h,m)
    
    a = g(z), if g is tanh,then g'(z)=1-a^2, note that np.power is element wise,
    dA1/dZ1 = (1 - np.power(A1, 2))

    so that dZ1 = W2.T@dZ2*(1 - np.power(A1, 2))
    '''
    dW1 = 1/m*dZ1@X.T
    db1 = 1/m*np.sum(dZ1, axis=1, keepdims=True)
    

    grads = {"dW1": dW1,
             "db1": db1,
             "dW2": dW2,
             "db2": db2}
    
    return grads

# update paramters

def update_parameters(parameters, grads, learning_rate = 1.2):
    """
    Updates parameters using the gradient descent update rule given above
    
    Arguments:
    parameters -- python dictionary containing your parameters 
    grads -- python dictionary containing your gradients 
    
    Returns:
    parameters -- python dictionary containing your updated parameters 
    """
    # Retrieve each parameter from the dictionary "parameters"
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]   
    
    # Retrieve each gradient from the dictionary "grads"
    dW1 = grads["dW1"]
    db1 = grads["db1"]
    dW2 = grads["dW2"]
    db2 = grads["db2"]    
    
    # Update rule for each parameter
    W1 = W1-learning_rate*dW1
    b1 = b1-learning_rate*db1
    W2 = W2-learning_rate*dW2
    b2 = b2-learning_rate*db2    
    
    parameters = {"W1": W1,
                  "b1": b1,
                  "W2": W2,
                  "b2": b2}
    
    return parameters


# integration
    
def nn_model(X, Y, n_h, num_iterations = 10000, print_cost=False):
    """
    Arguments:
    X -- dataset of shape (2, number of examples)
    Y -- labels of shape (1, number of examples)
    n_h -- size of the hidden layer
    num_iterations -- Number of iterations in gradient descent loop
    print_cost -- if True, print the cost every 1000 iterations
    
    Returns:
    parameters -- parameters learnt by the model. They can then be used to predict.
    """
    
    np.random.seed(3)
    n_x = layer_sizes(X, Y)[0]
    n_y = layer_sizes(X, Y)[2]
    
    # Initialize parameters
    parameters = initialize_parameters(n_x, n_h, n_y)

    for i in range(0, num_iterations):
        
        A2, cache = forward_propagation(X, parameters)
        cost = compute_cost(A2, Y)
        grads = backward_propagation(parameters, cache, X, Y)
        parameters = update_parameters(parameters, grads, learning_rate = 1.2)
        
        # Print the cost every 1000 iterations
        if print_cost and i % 1000 == 0:
            print ("Cost after iteration %d: %f" %(i, cost))

    return parameters

# predict using the trained models
    
def predict(parameters, X):
    """
    Using the learned parameters, predicts a class for each example in X
    
    Arguments:
    parameters -- python dictionary containing your parameters 
    X -- input data of size (n_x, m)
    
    Returns
    predictions -- vector of predictions of our model (red: 0 / blue: 1)
    """
    
    # Computes probabilities using forward propagation, and classifies to 0/1 using 0.5 as the threshold.
    A2, cache = forward_propagation(X, parameters)
    predictions = (A2 > 0.5) # logical broadcasting
    return predictions

# visualize models and evaluation
n_h = 100 # try different hidden layer units count and see which one is better. We can see that 1, 2 does not work, but greater than 20 we get overfitting
parameters = nn_model(X, Y, n_h, num_iterations = 10000, print_cost=True)
plot_decision_boundary(lambda x: predict(parameters, x.T), X, Y[0,:])
plt.show()
predictions = predict(parameters, X)
print ('Accuracy: %d' % float((np.dot(Y, predictions.T) + np.dot(1 - Y, 1 - predictions.T)) / float(Y.size) * 100) + '%')