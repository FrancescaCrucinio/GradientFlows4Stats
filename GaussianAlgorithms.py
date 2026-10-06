import numpy as np
from particles import resampling as rs
from scipy.stats import multivariate_normal, norm

def ULA_parallel(x0, m, C, eta, n_steps, N):
    """
    ULA for a 1D Gaussian N(m, C), with N parallel chains.

    x0:     array of shape (N,) containing initial states
    m, C:   target mean and variance
    eta:    ULA step size
    n_steps: number of iterations

    Returns:
        X: array of shape (n_steps, N)
           X[k, i] = state of chain i at iteration k
    """
    X = np.empty((n_steps, N))
    X[0] = x0

    for k in range(n_steps-1):
        X[k + 1] = (
            X[k]
            - eta * (X[k] - m) / C
            + np.sqrt(2 * eta) * np.random.randn(N)
        )

    return X

def parallel_tempering_rwm(
    x0,
    mu0,
    sigma0,
    mu_star,
    sigma_star,
    lambdas,
    proposal_std,
    n_steps,
):
    """
    Parallel tempering with RWM proposals targeting

        q_lambda(x) ∝ q_star(x)^lambda q_0(x)^(1-lambda)

    for 1D Gaussian q_0 and q_star.

    x0:
        Initial state at each temperature, shape (N,)

    lambdas:
        Temperatures, shape (N,), typically increasing from 0 to 1.

    Returns:
        X: shape (n_steps, N)
           X[t, i] is the state at temperature lambdas[i].
    """

    lambdas = np.asarray(lambdas, dtype=float)
    x = np.asarray(x0, dtype=float).copy()

    N = len(lambdas)

    X = np.empty((n_steps, N))
    X[0] = x

    def log_q_lambda(x, lam):
        return -0.5 * (
            lam * (x - mu_star)**2 / sigma_star
            + (1 - lam) * (x - mu0)**2 / sigma0
        )

    for t in range(n_steps-1):

        # RWM updates
        proposal_std = 2.38 * np.std(x)
        proposal = x + proposal_std * np.random.randn(N)

        log_alpha = np.empty(N)

        for i in range(N):
            log_alpha[i] = lambdas[i] * (
                -(proposal[i] - mu_star)**2 / (2 * sigma_star)
                + (x[i] - mu_star)**2 / (2 * sigma_star)
            ) + (1 - lambdas[i]) * (
                -(proposal[i] - mu0)**2 / (2 * sigma0)
                + (x[i] - mu0)**2 / (2 * sigma0)
            )

        accept = np.log(np.random.rand(N)) < log_alpha
        x[accept] = proposal[accept]

        # Adjacent temperature swaps
        start = np.random.randint(2)

        for i in range(start, N - 1, 2):
            j = i + 1

            log_alpha_swap = (
                log_q_lambda(x[j], lambdas[i])
                + log_q_lambda(x[i], lambdas[j])
                - log_q_lambda(x[i], lambdas[i])
                - log_q_lambda(x[j], lambdas[j])
            )

            if np.log(np.random.rand()) < log_alpha_swap:
                x[i], x[j] = x[j], x[i]

        X[t + 1] = x

    return X

def SMC_tempering(gamma, Niter, mu, sigma, x0):
    N = x0.size
    X = np.zeros((Niter, N))
    X[0,:] = x0
    W = np.zeros((Niter, N))
    W[0, :] = np.ones(N)/N
    for n in range(1, Niter):
        mean = np.sum(W[n-1, :] * X[n-1, :])
        std = np.sqrt(np.sum(W[n-1, :] * (X[n-1, :] - mean)**2))
        proposal_std = 2.38 * std
        t = gamma*n
        tpast = gamma*(n-1)
        l = 1-np.exp(-t)
        lpast = 1-np.exp(-tpast)
        if (n > 1):
            # resample
            ancestors = rs.resampling('stratified', W[n-1, :])
            X[n, :] = X[n-1, ancestors]
        prop = X[n, :] + proposal_std * np.random.randn(N)
        X[n, :] = rwm_accept_reject(prop, X[n, :], mu, sigma, l)
        # reweight
        delta = l - lpast
        logW = delta*(0.5*X[n, :]**2 - 0.5*(X[n, :]-mu)**2/sigma)
        W[n, :] = rs.exp_and_normalise(logW)
    return X, W


def rwm_accept_reject(prop, v, mu, sigma, l):
    log_acceptance = (
        (1-l)*0.5*(v**2 - prop**2)
        + l*(-0.5*(prop-mu)**2/sigma + 0.5*(v-mu)**2/sigma)
    )
    accepted = np.log(np.random.uniform(size = v.size)) <= log_acceptance
    output = np.copy(v)
    output[accepted] = prop[accepted]
    return output