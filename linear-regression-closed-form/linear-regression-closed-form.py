import numpy as np

def linear_regression_closed_form(X, y):
    """
    Compute the optimal weight vector using the normal equation.
    """
    X = np.array(X)
    y = np.array(y)
    
    # 1. Transpose of X
    XT = X.T
    
    # 2. Compute (X^T * X) - This must be XT @ X, not X @ XT
    xtx = XT @ X
    
    # 3. Compute the inverse
    xtx_inv = np.linalg.inv(xtx)
    
    # 4. Compute XT @ y
    xty = XT @ y
    
    # 5. Final weights: (X^T * X)^-1 * X^T * y
    w = xtx_inv @ xty
    
    return w

# Example Usage:
# X = np.array([[1, 1], [1, 2], [1, 3]]) # Including bias column
# y = np.array([1, 2, 3])
# print(linear_regression_closed_form(X, y))
pass