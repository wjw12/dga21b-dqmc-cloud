"""Real momenta 0 or pi. Input axes are sample, imaginary time, site."""
import numpy as np

def spin_curve(fields, phase, beta, u):
    _, slices, sites = fields.shape
    def lag(weight):
        mode = fields @ weight
        power = abs(np.fft.rfft(mode, axis=1))**2
        return np.fft.irfft(power, n=slices, axis=1) / (sites*slices)
    raw = lag(phase)
    uniform = lag(np.ones(sites))
    # Replace the uniform equal-time term by its finite-lag average.
    raw[:, 0] += uniform[:, 1:].mean(axis=1) - uniform[:, 0]
    # tanh(lambda)^2 = 1 - exp(-U dt), S_z = (n_up - n_down)/2
    raw /= 4 * (-np.expm1(-u*beta/slices))
    return np.concatenate([raw, raw[:, :1]], axis=1)
