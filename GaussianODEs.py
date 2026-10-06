import numpy as np
from scipy.linalg import expm

def W(t, m, m0, C, C0):
    mt = m + np.exp(-t / C) * (m0 - m)
    Ct = C + (C0 - C) * np.exp(-2 * t / C)
    return mt, Ct

def FR(t, m, m0, C, C0):
    Ct = 1.0 / (1.0 / C + np.exp(-t) * (1.0 / C0 - 1.0 / C))
    mt = m + np.exp(-t) * Ct / C0 * (m0 - m)
    return mt, Ct
    
def KL(mu, sigma, mu_target, sigma_target):
    return 0.5*np.log(sigma_target/sigma)+(sigma+(mu-mu_target)**2)/(2*sigma_target) - 0.5