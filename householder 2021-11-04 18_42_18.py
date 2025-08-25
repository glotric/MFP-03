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


def householder(A, i, j):
    m, n = np.shape(A)
    v = np.zeros(m)
    alfa = 0.
    for k in range(i, m):
        alfa += A[k, j]**2
        v[k] = A[k, j]

    alfa = -np.sign(A[i, j]) * np.sqrt(alfa)
    r = np.sqrt(0.5 * (alfa**2 - A[i, j] * alfa))

    v[i] -= alfa
    v = v / (2 * r)

    return np.eye(m) - 2 * np.outer(v, v)


def householder_iter(A, eps=1e-10):
    m, n = np.shape(A)
    V = np.eye(m)
    k = 1
    while nesim(A) > eps:
        for j in range(1, n):
            P = householder(A, j, j)
            A = np.matmul(P, np.matmul(A, P))
            V = np.matmul(V, P)
        k += 1

    return A, V

#H = hamilton.H(4, 0.25)

#print(householder_iter(H))