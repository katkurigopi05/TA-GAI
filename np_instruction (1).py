# numpy is a library for scientific computing in Python. It provides a high-performance multidimensional array object.
# it is very convinient to do linear algebra with numpy arrays

import numpy as np

# defining one dimension array
array1 = np.array([1,2,3,4,5,6])
print(array1)
print(type(array1))

# defining two dimensional array, you can see this as a matrix
array2 = np.array([[1,2,3],[3,2,1]])
print(array2)

# shape of array
print(array1.shape) # rank 1 array-> it can be a column or a row array
print(array2.shape)

# generate zero arrays of some array's shape, usually used for initialization
print(np.zeros(array2.shape))
print(np.ones(array2.shape))

# create identity matrix
array3 = np.eye(4) # 4 is the size of the identity matrix
print(array3)

# most np functions are elementwise
x = np.array([[1, 2, 3],[4,5,6]])
print(np.exp(x))
print(np.sqrt(x))
print(1/x)

# broadcasting
array3 = np.array([[1,2,3],[3,2,1]])
print(array3)
print(array3 + 1) # 1 is added to every elementin the array3
print(array3 + np.array([1,2,3]).reshape(1,3)) # 1,2,3 is converted into a 1 by 3 array, and added to reach row or array 3
print(array3 + np.array([1,2]).reshape(2,1)) # 1,2 is converted into a 2 by 1 array, and added to each row of array3

# taking advantage of the broadcasting property and np library element wise calculation in defining functions
import numpy as np
import math

def sigmoid1(x):
   
    s = 1/(1+math.exp(-x))
    
    return s

def sigmoid2(x):
   
    s = 1/(1+np.exp(-x))
    
    return s

print(sigmoid1(3))
print(sigmoid1(np.array([[1,2,3],[4,5,6]])))

print(sigmoid2(3))
print(sigmoid2(np.array([[1,2,3],[4,5,6]])))

# degenerate/rank-one array
import numpy as np
x = np.array([1,2,3])
print(x.shape) # you have no idea whether it is a row array or column array
# you better reshape
print(x.reshape(1,3))
print(x.reshape(3,1))

# np array slicing
x = np.array([[1, 2, 3],[4,5,6]])
print(x)
print(x[:,1]) # second column, index starts from 0
print(x[1,2]) # the second row, the third column
print(x[:,1:3]) # first column, the second and third column, note 1:3 means 1 and 2

# higher dimentional np array
x = np.array([[[1,2,3],
             [4,5,6]],

            [[0,1,2],
             [3,4,5]],
             
            [[-1,0,1],
             [2,3,4]]])
print(x)
print(x.shape)
print(x[:,0,:].shape)

# transpose
b = np.array([[1,2],
            [3,4],
            [5,6]]
		  )
print(b.T)

# matrix multiplication
import numpy as np

b = np.array([[1,2],
            [3,4],
            [5,6]]
		  )  # (3,2)

c = np.array([[1,2,3],
            [4,5,6]]) # (2,3)

# b@c = (3,2) @ (2,3) = (3,3)
# c@b = (2,3) @ (3,2) = (2,2)

print(c)

print(np.matmul(b,c))
print(np.matmul(c,b)) # the sequence matters
print(b@c)
print(c@b)
print(b*c) # this is element wise multiplication, cannot be done here
# np.matmul can be treated as the same as the np.dot
# also np.matmul(b,c) = b@c
# but the star * means element multiplication, the two matrix joining the * operation must be the same shape, otherwise broadcasting will be applied.

import numpy as np
x = np.array([[1,2,3]])
y = np.array([[3,2,1]])
print(x*y)
print(x*y.T) # broad casting will be applied, x becomes three rows of [1,2,3], and y becomes three columns of [3,2,1]

# convert from list to array
lst = [1, 7, 0, 6, 2, 5, 6]
arr = np.array(lst)
print(arr)
print(arr.shape)

lst2 = [[1, 2, 3], [4, 5, 6]]
arr2 = np.array(lst2)
print(arr2)
print(arr2.shape)

# array flatten
arr = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(arr.flatten())
print(arr.reshape(-1))

# multidimentional flatten 
x = np.array([[[1,2,3],
             [4,5,6]],

            [[0,1,2],
             [3,4,5]],
             
            [[-1,0,1],
             [2,3,4]]]) #  3,2,3 -> 1,6,3/1,2,9 

print(x.reshape(-1,2,9).shape)
# to remove that first dimension we can simply do
print(x.reshape(-1,2,9))

# remove redundant dimension
x = np.zeros((10,10,1))
x.shape
y = x[:,:,0]
print(y.shape)

# add one dimension
x = np.zeros((10,10))
y = x[:,:,np.newaxis]
print(y.shape)
print(y)
y = x[:,np.newaxis,:]
print(y.shape)
print(y)

# np max
import numpy as np
data = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6,0.1, 0.2,
                 0.3, 0.4, 0.5, 0.6]).reshape((2,3,2))
print(data)
print()
print(np.max(data,axis = 1,keepdims = True)) # for example: for the first floor (first dim = 1), and the first column on that floor (third dim = 1), -> we have the 0.1, 0.3, 0,5. Then we calculate the max -> 0.5 
print(np.max(data,axis = 1,keepdims = True).shape)
print(np.max(data,axis = 1,keepdims = False))
print(np.max(data,axis = 1,keepdims = False).shape)

# np sum
import numpy as np
data = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6,0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).reshape((2,3,2))
print(data)
print()
print(np.sum(data,axis = 1,keepdims = True)) # for example: for the first floor (first dim = 1), and the first column on that floor (third dim = 1), -> we have the 0.1, 0.3, 0,5. Then we calculate the sum -> 0.9
print(np.sum(data,axis = 1,keepdims = True).shape)
print(np.sum(data,axis = 1,keepdims = False))
print(np.sum(data,axis = 1,keepdims = False).shape)

# normalize only across one selected axis with np
import numpy as np
data = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6,0.1,
                 0.2, 0.3, 0.4, 0.5, 0.6]).reshape(
                     (2,3,2))
print(data)
axis=1
themax = np.max(data,axis = 1,keepdims = True) # shape (2,1,2)
themin = np.min(data,axis = 1,keepdims = True) # shape (2,1,2)
normalized = (data - themin)/(themax - themin) # for higer dimension arrays, if you don't indicate the extra axis to broadcast, np don't know how to broadcase, it will result in errors 
print(normalized) 

# multidimentional np index
import numpy as np
x = np.array(range(1,17)).reshape(4,4)
print(x)
index1 = np.array([0,1,2,3])
index2 = np.array([1,0,1,0])
print(x[index1,index2]) # the first number is row 0 and column 1, the second number is row 1 column 0.

# compare two np array
import numpy as np
x1 = np.array([1,2,3,4])
x2 = np.array([2,2,2,2])
print(x1 == x2)
print(np.sum(x1 == x2))

# check if two arrays are exactly the same
np.array_equal(x1, x2)
x1==x2

# generate identity matrix
import numpy as np
print(np.diag(np.ones(10))) # this is 10 by 10 identity matrix
# or just np.eye(10)

# one hot encoding a list
y = [1,2,3,4,1,0] # so we have 5 differnet classes
y_oh = np.eye(5)[np.array(y),] # note that we need to convert y into np array and then use the np array as indices. we cannot directly use y as indices
                                # the entire np array np.array(y) is the row indices.
'''
the y_oh is
[[0. 1. 0. 0. 0.]
 [0. 0. 1. 0. 0.]
 [0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 1.]
 [0. 1. 0. 0. 0.]
 [1. 0. 0. 0. 0.]]
'''                 