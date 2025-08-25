import hamilton
import numpy as np
from numpy import linalg
import matplotlib.pyplot as plt

def nesim(A):
    m, n = np.shape(A)
    M = np.copy(A)
    sum = 0
    for i in range(2, m):
        for j in range(1, i-1):
            sum += M[i, j] ** 2
    return np.sqrt(2*sum)



# iz numericnih metod
def jacobi(A, i, j):
    m, n = np.shape(A)
    phi = (np.abs(A[j, j] - A[i, i])) / (2*A[i, j])
    t = 1. / (np.abs(phi) + np.sqrt(phi**2 + 1.))
    c = 1. / np.sqrt(t**2 + 1.)
    s = t * c

    P = np.eye(m)
    P[i, i] = c
    P[j, j] = c
    P[i, j] = s
    P[j, i] = -s

    return P


def jacobi_iter(A, eps=1e-10):
    m, n = np.shape(A)
    V = np.eye(m)

    k = 1
    while nesim(A) > eps:
        for i in range(1, m):
            for j in range(1, n):
                if i != j:
                    P = jacobi(A, i, j)
                    A = np.matmul(P.T, np.matmul(A, P))
                    V = np.matmul(V, P)

        k += 1

    return A, V