"""Numba kernels for the SAFE model."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def dgdt_to_pns_numba(dgdt: np.ndarray, dt: float, params: np.ndarray) -> np.ndarray:
    n_samples = dgdt.shape[0]
    n_axes = dgdt.shape[1]
    pns = np.empty((n_samples, n_axes), dtype=np.float64)

    for axis in range(n_axes):
        tau1 = params[axis, 0]
        tau2 = params[axis, 1]
        tau3 = params[axis, 2]
        a1 = params[axis, 3]
        a2 = params[axis, 4]
        a3 = params[axis, 5]
        stim_limit = params[axis, 6]
        g_scale = params[axis, 8]

        alpha1 = dt / (tau1 * 1e-3 + dt)
        alpha2 = dt / (tau2 * 1e-3 + dt)
        alpha3 = dt / (tau3 * 1e-3 + dt)

        one_minus_alpha1 = 1.0 - alpha1
        one_minus_alpha2 = 1.0 - alpha2
        one_minus_alpha3 = 1.0 - alpha3

        fw1 = 0.0
        fw2 = 0.0
        fw3 = 0.0

        for sample in range(n_samples):
            value = dgdt[sample, axis]
            abs_value = abs(value)
            fw1 = alpha1 * value + one_minus_alpha1 * fw1
            fw2 = alpha2 * abs_value + one_minus_alpha2 * fw2
            fw3 = alpha3 * value + one_minus_alpha3 * fw3
            pns[sample, axis] = (
                (a1 * abs(fw1) + a2 * fw2 + a3 * abs(fw3))
                / stim_limit
                * g_scale
                * 100.0
            )

    return pns


@njit(cache=True)
def gwf_to_pns_numba(gwf: np.ndarray, dt: float, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_samples = gwf.shape[0] - 1
    n_axes = gwf.shape[1]
    dgdt = np.empty((n_samples, n_axes), dtype=np.float64)
    pns = np.empty((n_samples, n_axes), dtype=np.float64)

    for axis in range(n_axes):
        tau1 = params[axis, 0]
        tau2 = params[axis, 1]
        tau3 = params[axis, 2]
        a1 = params[axis, 3]
        a2 = params[axis, 4]
        a3 = params[axis, 5]
        stim_limit = params[axis, 6]
        g_scale = params[axis, 8]

        alpha1 = dt / (tau1 * 1e-3 + dt)
        alpha2 = dt / (tau2 * 1e-3 + dt)
        alpha3 = dt / (tau3 * 1e-3 + dt)

        one_minus_alpha1 = 1.0 - alpha1
        one_minus_alpha2 = 1.0 - alpha2
        one_minus_alpha3 = 1.0 - alpha3

        fw1 = 0.0
        fw2 = 0.0
        fw3 = 0.0

        for sample in range(n_samples):
            value = (gwf[sample + 1, axis] - gwf[sample, axis]) / dt
            dgdt[sample, axis] = value
            abs_value = abs(value)
            fw1 = alpha1 * value + one_minus_alpha1 * fw1
            fw2 = alpha2 * abs_value + one_minus_alpha2 * fw2
            fw3 = alpha3 * value + one_minus_alpha3 * fw3
            pns[sample, axis] = (
                (a1 * abs(fw1) + a2 * fw2 + a3 * abs(fw3))
                / stim_limit
                * g_scale
                * 100.0
            )

    return pns, dgdt


@njit(cache=True)
def gwf_to_pns_numba_only(gwf: np.ndarray, dt: float, params: np.ndarray) -> np.ndarray:
    n_samples = gwf.shape[0] - 1
    n_axes = gwf.shape[1]
    pns = np.empty((n_samples, n_axes), dtype=np.float64)

    for axis in range(n_axes):
        tau1 = params[axis, 0]
        tau2 = params[axis, 1]
        tau3 = params[axis, 2]
        a1 = params[axis, 3]
        a2 = params[axis, 4]
        a3 = params[axis, 5]
        stim_limit = params[axis, 6]
        g_scale = params[axis, 8]

        alpha1 = dt / (tau1 * 1e-3 + dt)
        alpha2 = dt / (tau2 * 1e-3 + dt)
        alpha3 = dt / (tau3 * 1e-3 + dt)

        one_minus_alpha1 = 1.0 - alpha1
        one_minus_alpha2 = 1.0 - alpha2
        one_minus_alpha3 = 1.0 - alpha3

        fw1 = 0.0
        fw2 = 0.0
        fw3 = 0.0

        for sample in range(n_samples):
            value = (gwf[sample + 1, axis] - gwf[sample, axis]) / dt
            abs_value = abs(value)
            fw1 = alpha1 * value + one_minus_alpha1 * fw1
            fw2 = alpha2 * abs_value + one_minus_alpha2 * fw2
            fw3 = alpha3 * value + one_minus_alpha3 * fw3
            pns[sample, axis] = (
                (a1 * abs(fw1) + a2 * fw2 + a3 * abs(fw3))
                / stim_limit
                * g_scale
                * 100.0
            )

    return pns
