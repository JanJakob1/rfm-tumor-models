import os
import numpy as np

from tqdm import tqdm
from matplotlib import cm 
from scipy.fft import fft2, ifft2 


"""
Python script for solving the Cahn-Hilliard equation using an implicit pseudo-spectral method.
C++-Alternative: https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/tree/ef876060bd10bb7a2fa69019f59f3f17a655f8d2/examples/cahn_hilliard
"""


def finterf(c_hat, K2, kappa):
    """
    The interfacial free energy density 
    """
    return kappa*ifft2(K2*c_hat**2).real


def fbulk(c, W):
    """
    The bulk free energy density f(c) = W*c^2(1-c)^2
    """
    return W*c**2*(1-c)**2


def dffbulk(c, W):
    """
    The derivative of the bulkd free energy density
    """
    return 2*W*(c*(1-c)**2)-(1-c)*c**2


def solnmap_cahn_hilliard(IC, L, N, W, M, kappa, T, dt):
    
    h = L / N
    Nsteps = int(T/dt) 
   
    kx = ky = np.fft.fftfreq(N, d=h) / L
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2

    # The anti-aliasing factor
    kmax_dealias = kx.max() * 2.0 / 3.0
    dealias = (np.abs(KX) < kmax_dealias) & (np.abs(KY) < kmax_dealias)

    c_hat = np.empty((N, N), dtype=np.complex64)
    dfdc_hat = np.empty((N, N), dtype=np.complex64)
    c = np.empty((Nsteps, N, N), dtype=np.float32)

    c[0] = IC
    c_hat = np.fft.fft2(c[0])
    
    for i in range(1, Nsteps):
        dfdc_hat[:] = np.fft.fft2(dffbulk(c[i-1], W))
        dfdc_hat *= dealias
        c_hat = (c_hat - dt * K2 * M * dfdc_hat) / (1 + dt * M * kappa * K2**2)
        c[i] = np.fft.ifft2(c_hat).real

    return c[-1]