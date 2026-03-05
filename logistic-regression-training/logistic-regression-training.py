import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    # Write code here

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    N, D = X.shape
    w=np.zeros(D)
    b=0.0

    for _ in range(steps):

        #forward pass
        z=X@w+b
        p=_sigmoid(z)

        #gradients(dL/dw and dL/db)
        dw=(X.T@(p-y))/N
        db=np.mean(p-y)

        #updates 
        w=w-lr*(dw)
        b=b-lr*(db)
        
        
    return (w,b)
    

    
    
    pass