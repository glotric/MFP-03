import hamilton
import numpy as np
from numpy import linalg
import matplotlib.pyplot as plt
import time
#import seaborn as sns; sns.set_theme()
import math
from scipy import special as spec

from householder import householder_iter
from jacobi import jacobi_iter
from givens import givens_iter


def val_eig(A):
    M = np.copy(A)
    w, v = linalg.eig(M)
    return np.sort(w)


def val_hou(A, eps=1e-10):
    M = np.copy(A)
    w, v = householder_iter(M, eps)
    return np.sort(np.diag(w))


def val_giv(A, eps=1e-10):
    M = np.copy(A)
    w, v = givens_iter(M, eps)
    return np.sort(np.diag(w))


def val_jac(A, eps=1e-10):
    M = np.copy(A)
    w, v = jacobi_iter(M, eps)
    return np.sort(np.diag(w))


#   Primerjave lambd pa to
'''nmax = 10
n = [10, 25, 50, 75, 100]

ls = np.linspace(0, 1, 5)
l = 0.25
manevri = np.zeros((5, nmax))
i = 0
for l in ls:
    A = hamilton.H(nmax, l)
    val, vec = linalg.eig(A)
    manevri[i] = np.sort(val)
    i += 1

for i in range(10):
    plt.plot(ls, manevri[:, i], label='$N=${}'.format(i+1))
plt.title('lastne vrednosti za matriko velikosti 10')
plt.xlabel('$\lambda$')
plt.ylabel('lastne vrednosti')
plt.legend()
plt.grid()
plt.show()
'''


#   Test eigenfunkcij
#print(val_jac(hamilton.H(40, 0.25)))
#print(val_hou(hamilton.H(100, 0.25)))
#print(val_eig(hamilton.H(5, 0.25)))
#print(val_giv(hamilton.H(5, 0.25)))


#   Primerjave Qjev
'''n = 20
lam = 0.25

H0 = hamilton.H(n, 0)
H1 = hamilton.H(n, lam, 1)
H2 = hamilton.H(n, lam, 2)
H4 = hamilton.H(n, lam, 4)

w0 = val_eig(H0)
w1 = val_eig(H1)
w2 = val_eig(H2)
w4 = val_eig(H4)
wavg = (w1+w2+w4) / 3

plt.plot([i+1 for i in range(n)], abs(wavg-w1)/wavg, label=r'$\langle i|q^4|j\rangle$')
plt.plot([i+1 for i in range(n)], abs(wavg-w2)/wavg, label=r'$\langle i|q^2|j\rangle^2$')
plt.plot([i+1 for i in range(n)], abs(wavg-w4)/wavg, label=r'$\langle i|q|j\rangle^4$')

#plt.plot([i+1 for i in range(n)], w1, label=r'$\langle i|q^4|j\rangle$')
#plt.plot([i+1 for i in range(n)], w2, label=r'$\langle i|q^2|j\rangle^2$')
#plt.plot([i+1 for i in range(n)], w4, label=r'$\langle i|q|j\rangle^4$')

plt.title('relativna odstopanja $q$-jev od povprečja; $N={}$, $\lambda={}$'.format(n, lam))
plt.xlabel('$n$')
plt.ylabel('$\delta eig(H) / eig(H)$')
plt.grid()
plt.legend()
plt.show()'''


#   Primerjava metod za l.vr.
'''N = 300
lam = 0.25

H0 = hamilton.H(N, 0)
H = hamilton.H(N, lam)

t1=time.time()
#hou = val_hou(H)
t2=time.time()
#jac = val_jac(H)
t3=time.time()
giv = val_giv(H)
t4=time.time()
eig = val_eig(H)
t5=time.time()

print('Times\jac:{}\n hou:{}\n giv:{}\n eig:{}'.format(t3-t2, t2-t1, t4-t3, t5-t4))


plt.plot([i for i in range(N)], eig, label='numpy.linalg.eig')
#plt.plot([i for i in range(N)], jac, label='Jacobi')
plt.plot([i for i in range(N)], giv, label='Givens', linestyle='--')
#plt.plot([i for i in range(N)], hou, label='Householder', linestyle=':')

#plt.plot([i for i in range(N)], abs(jac-eig)/eig, label='Jacobi')
#plt.plot([i for i in range(N)], abs(giv-eig)/eig, label='Givens', linestyle='--')
#plt.plot([i for i in range(N)], abs(hou-eig)/eig, label='Householder', linestyle=':')

plt.title('lastne vrednosti; $N={}$, $\lambda={}$'.format(N, lam))
plt.xlabel('$n$')
plt.ylabel('eig($H$)')
plt.yscale('log')
plt.grid()
plt.legend()
plt.show()'''

#   Vizualizacija lastnih funkcij
#   Vizualizacija lastnih vektorjev

'''def vektorji_viz(n, lam, color='Greens'):
    H = hamilton.H(n, lam)
    val, vec = linalg.eigh(H)

    fig = plt.figure()
    fig.suptitle('Vizualizacija lastnih vektorjev; $N={}$, $\lambda={}$'.format(n, lam))
    
    sns.heatmap(vec, cmap=color)
    plt.show()

vektorji_viz(10, 0, 'Blues')
vektorji_viz(10, 1, 'Blues')
vektorji_viz(20, 0.25, 'Reds')
vektorji_viz(10, 0.1, 'Blues')'''


#   Razsežnost problema
'''NJI = [10, 20, 30, 40, 50, 75, 100]
ls = np.linspace(0, 0.5, 5)

ref = val_eig(hamilton.H(1000, ls[2]))

for N in NJI[::-1]:
    H = hamilton.H(N, ls[2])
    val = val_giv(H)
    plt.plot([n for n in range(N)], np.abs(val-ref[:N])/ref[:N], label=f'matrika {N}x{N}')


plt.title('Relativne napake lastnih vrednosti; $\lambda={}$'.format(ls[2]))
plt.xlabel('$n$')
plt.ylabel('$\delta$eig($H$)')
#plt.yscale('log')
plt.grid()
plt.legend()
plt.show()'''


#Odvisnost od lambde
ls = np.linspace(0, 0.5, 7)
N = 100
m = 12
vals = np.zeros((7, 100))

i = 0
for l in ls:
    H = hamilton.H(N, l)
    vals[i] = val_eig(H)
    i += 1

for j in range(10):
    plt.plot(ls, vals[:, j], label=f'l. vrednost {j+1}')


plt.title('Odvisnost določene lastne vrednosti od $\lambda$; $N={}$'.format(N))
plt.xlabel('$\lambda$')
plt.ylabel('eig($H$)')
#plt.yscale('log')
plt.grid()
plt.legend()
plt.show()