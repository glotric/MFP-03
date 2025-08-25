import math
import numpy as np
from numpy import linalg
import matplotlib.pyplot as plt

# Harmonični oscilator
def HO(n):
    ho = np.zeros((n, n))
    for i in range(n):
        ho[i, i] = i + 0.5
    return ho


def kdelta(i, j):
    return 1 if i == j else 0

# matrika <i|q|j>
def q1(n):
    Q = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Q[i, j] = 0.5 * np.sqrt(i + j + 1) * kdelta(np.abs(i-j), 1)
    return Q

# matrika <i|q^2|j>
def q2(n):
    Q = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = np.sqrt(j* (j - 1)) * kdelta(i, j-2)
            b = (2 * j + 1) * kdelta(i, j)
            c = np.sqrt((j + 1) * (j + 2)) * kdelta(i, j+2)
            Q[i, j] = 0.5 * (a + b + c)
    return Q


# matrika <i|q^4|j>
# direktni izračun
def q4a(n):
    Q = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C = 1/(2 ** 4) * np.sqrt((2 ** (i - j) * math.factorial(i))/(math.factorial(j)))
            a = kdelta(i, j+4)
            b = 4 * (2 * j + 3) * kdelta(i, j + 2)
            c = 12 * (2 * j ** 2 + 2 * j + 1) * kdelta(i, j)
            d = 16 * j * (2 * j ** 2 - 3 * j + 1) * kdelta(i, j - 2)
            e = 16 * j * (j ** 3 - 6 * j ** 2 + 11 * j - 6) * kdelta(i, j - 4)
            Q[i, j] = C * (a + b + c + d + e)
    return Q

# kvadrat matrike <i|q^2|j>
def q4b(n):
    return np.matmul(q2(n), q2(n))

# zmnožek matrik <i|q|j>
def q4c(n):
    Q = q1(n)
    for i in range(3):
        Q = np.matmul(q1(n), Q)
    return Q


def H(n, l, q=2):
    H0 = HO(n)
    if q==1:
        Q = q4a(n)
    elif q==2:
        Q = q4b(n)
    elif q==4:
        Q = q4c(n)
    else: return HO

    return H0 + l * Q