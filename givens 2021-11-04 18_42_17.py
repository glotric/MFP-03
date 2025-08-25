import hamilton
import numpy as np
from numpy import linalg
import matplotlib.pyplot as plt

H = hamilton.H(100, 0.25)

def nesim(A):
    m, n = np.shape(A)
    M = np.copy(A)
    sum = 0
    for i in range(2, m):
        for j in range(1, i-1):
            sum += M[i, j] ** 2
    return np.sqrt(2*sum)


# iz numericnih metod
def givens(A):
    m, n = np.shape(A)
    Q = np.eye(n)
    k = np.min([n, m-1])

    for j in range(k):
        for i in range(j+1, m):
            if not A[i, j] == 0:
                r = np.sqrt(A[j, j]**2 + A[i, j]**2)
                c = A[j, j] / r
                s = A[i, j] / r
                rot = np.array([[c, s], [-s, c]])
                A[[j, i], j:] = np.matmul(rot,A[[j, i], j:])
                Q[[j, i], :] = np.matmul(rot, Q[[j, i], :])

    R = np.triu(A)
    return Q.T, R


def givens_iter(A, eps=1e-10):
    m, n = np.shape(A)
    V = np.eye(m)

    k = 1
    while nesim(A) > eps:
        Q, R = givens(A)
        A = np.matmul(R, Q)
        V = np.matmul(V, Q)

        k += 1
    
    return A, V
