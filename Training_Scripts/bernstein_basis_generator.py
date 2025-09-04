
import numpy as np

from scipy.special import binom

def Bernstein_poly(n, v, x):    
    if v<0 or v>n or n<=0:
        return 0*x
    return binom(n, v)*(1-x)**(n-v)*(x**v)

def d_Bernstein_poly(n, v, x):
    return n*(Bernstein_poly(n-1, v-1, x)-Bernstein_poly(n-1, v, x))

def dd_Bernstein_poly(n, v, x):
    return n*(n-1)*(Bernstein_poly(n-2, v-2, x)-2*Bernstein_poly(n-2, v-1, x) + Bernstein_poly(n-2, v, x))

def Bernstein_basis_matrices(order, start, end, horizon):
    l=end-start
    xs = np.linspace(0.0, 1.0, horizon).reshape(-1,1)
    P = np.hstack([Bernstein_poly(order, v, xs) for v in range(order+1)])
    Pdot = np.hstack([d_Bernstein_poly(order, v, xs) for v in range(order+1)])/l
    Pddot = np.hstack([dd_Bernstein_poly(order, v, xs) for v in range(order+1)])/l**2
    return P, Pdot, Pddot




