import numpy as np
def step(grad, lr):
    # grad: this batch's gradient, [for w1, for w2] (a numpy array); it points uphill. Ordinary ones are 2.5 to 5 long
    # lr: the learning rate, 0.1
    # return the update to add to the weights, [change to w1, change to w2]
    #gradient clipping 
    length = np.linalg.norm(grad)

    if length>5:
        grad = grad * (5/length)

    return -lr*grad
