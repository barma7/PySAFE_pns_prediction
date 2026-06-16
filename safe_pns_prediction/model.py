"""SAFE model numerical routines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hardware import Hardware, check_hardware, longest_time_const
from .waveforms import rotmat_random

try:  # Optional acceleration path.
    from ._numba import dgdt_to_pns_numba, gwf_to_pns_numba, gwf_to_pns_numba_only

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without numba installed
    dgdt_to_pns_numba = None
    gwf_to_pns_numba = None
    gwf_to_pns_numba_only = None
    NUMBA_AVAILABLE = False


@dataclass
class PNSResult:
    pns: np.ndarray
    gwf: np.ndarray
    rf: np.ndarray
    dgdt: np.ndarray
    dt: float
    hw: Hardware
    backend: str


def _matlab_round_positive(value: float) -> int:
    return int(np.floor(value + 0.5))


def _as_2d_waveform(gwf) -> np.ndarray:
    arr = np.asarray(gwf, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("gwf must be a 1D or 2D array")
    if arr.shape[1] < 1 or arr.shape[1] > 3:
        raise ValueError("gwf must have between 1 and 3 columns")
    if arr.shape[0] < 1:
        raise ValueError("gwf must contain at least one sample")
    return np.ascontiguousarray(arr)


def _as_rf(rf, n_samples: int) -> np.ndarray:
    if rf is None:
        return np.ones(n_samples, dtype=np.float64)
    arr = np.asarray(rf, dtype=np.float64).reshape(-1)
    if arr.size != n_samples:
        raise ValueError("rf must have the same number of samples as gwf")
    return arr


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        return "numba" if NUMBA_AVAILABLE else "scipy"
    if backend == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("Numba backend requested but numba is not available")
    if backend not in {"numba", "scipy", "numpy"}:
        raise ValueError("backend must be 'auto', 'numba', 'scipy', or 'numpy'")
    return backend


def _tau_lowpass_numpy(values: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float64)
    if values.size == 0:
        return out
    out[0] = alpha * values[0]
    one_minus_alpha = 1.0 - alpha
    for index in range(1, values.size):
        out[index] = alpha * values[index] + one_minus_alpha * out[index - 1]
    return out


def _dgdt_to_pns_scipy_or_numpy(
    dgdt: np.ndarray,
    dt: float,
    params: np.ndarray,
    use_scipy: bool,
) -> np.ndarray:
    if use_scipy:
        try:
            from scipy.signal import lfilter
        except ImportError:  # pragma: no cover
            use_scipy = False

    pns = np.zeros_like(dgdt, dtype=np.float64)
    for axis in range(dgdt.shape[1]):
        tau1, tau2, tau3, a1, a2, a3, stim_limit, _, g_scale = params[axis]
        alpha1 = dt / (tau1 * 1e-3 + dt)
        alpha2 = dt / (tau2 * 1e-3 + dt)
        alpha3 = dt / (tau3 * 1e-3 + dt)
        values = dgdt[:, axis]

        if values.size == 0 or np.all(values == 0):
            continue

        if use_scipy:
            stim1_lp = lfilter([alpha1], [1.0, -(1.0 - alpha1)], values)
            stim2_lp = lfilter([alpha2], [1.0, -(1.0 - alpha2)], np.abs(values))
            stim3_lp = lfilter([alpha3], [1.0, -(1.0 - alpha3)], values)
        else:
            stim1_lp = _tau_lowpass_numpy(values, alpha1)
            stim2_lp = _tau_lowpass_numpy(np.abs(values), alpha2)
            stim3_lp = _tau_lowpass_numpy(values, alpha3)

        pns[:, axis] = (
            a1 * np.abs(stim1_lp) + a2 * stim2_lp + a3 * np.abs(stim3_lp)
        ) / stim_limit * g_scale * 100.0

    return pns


def pns_model(dgdt, dt: float, hw_axis, backend: str = "auto") -> np.ndarray:
    """Evaluate the SAFE model for one gradient axis.

    ``dgdt`` is in T/m/s, ``dt`` is in seconds, and tau values are in ms.
    """

    values = np.asarray(dgdt, dtype=np.float64).reshape(-1, 1)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)

    params = np.asarray(
        [
            [
                hw_axis.tau1,
                hw_axis.tau2,
                hw_axis.tau3,
                hw_axis.a1,
                hw_axis.a2,
                hw_axis.a3,
                hw_axis.stim_limit,
                hw_axis.stim_thresh,
                hw_axis.g_scale,
            ]
        ],
        dtype=np.float64,
    )
    actual_backend = _resolve_backend(backend)
    if actual_backend == "numba":
        return dgdt_to_pns_numba(np.ascontiguousarray(values), float(dt), params)[:, 0]
    return _dgdt_to_pns_scipy_or_numpy(
        values,
        float(dt),
        params,
        use_scipy=actual_backend == "scipy",
    )[:, 0]


def gwf_to_pns(
    gwf,
    rf=None,
    dt: float = 1e-3,
    hw: Hardware | None = None,
    do_padding: bool = True,
    backend: str = "auto",
    return_result: bool = False,
):
    """Predict PNS for a gradient waveform.

    Parameters mirror ``safe_gwf_to_pns.m``. ``gwf`` is in T/m and ``dt`` is
    in seconds. ``rf`` is retained in the returned result for MATLAB parity
    but is not used by the SAFE model.
    """

    if hw is None:
        raise ValueError("hw must be provided")
    check_hardware(hw, raise_on_error=True)

    gwf_arr = _as_2d_waveform(gwf)
    rf_arr = _as_rf(rf, gwf_arr.shape[0])

    if do_padding:
        zpt = longest_time_const(hw) * 4.0 / 1000.0
        n_before = _matlab_round_positive(zpt / 4.0 / float(dt))
        n_after = _matlab_round_positive(zpt / float(dt))
        gwf_arr = np.vstack(
            [
                np.zeros((n_before, gwf_arr.shape[1]), dtype=np.float64),
                gwf_arr,
                np.zeros((n_after, gwf_arr.shape[1]), dtype=np.float64),
            ]
        )
        rf_arr = np.concatenate(
            [
                np.zeros(n_before, dtype=np.float64),
                rf_arr,
                np.zeros(n_after, dtype=np.float64),
            ]
        )

    params = hw.parameter_matrix(gwf_arr.shape[1])
    actual_backend = _resolve_backend(backend)

    if actual_backend == "numba" and return_result:
        pns, dgdt = gwf_to_pns_numba(np.ascontiguousarray(gwf_arr), float(dt), params)
    elif actual_backend == "numba":
        pns = gwf_to_pns_numba_only(np.ascontiguousarray(gwf_arr), float(dt), params)
        dgdt = None
    else:
        dgdt = np.diff(gwf_arr, axis=0) / float(dt)
        pns = _dgdt_to_pns_scipy_or_numpy(
            dgdt,
            float(dt),
            params,
            use_scipy=actual_backend == "scipy",
        )

    if return_result:
        if dgdt is None:
            dgdt = np.diff(gwf_arr, axis=0) / float(dt)
        return pns, PNSResult(
            pns=pns,
            gwf=gwf_arr,
            rf=rf_arr,
            dgdt=dgdt,
            dt=float(dt),
            hw=hw,
            backend=actual_backend,
        )
    return pns


def gwfl_to_pns(
    gwfl: Sequence,
    rfl,
    dtl,
    hw: Hardware,
    do_padding: bool = True,
    backend: str = "auto",
):
    """Evaluate a list of gradient waveforms and return the worst index.

    The returned index is Python-style zero-based.
    """

    pns_list = []
    pns_max = []
    for index, cgwf in enumerate(gwfl):
        crf = rfl[index] if isinstance(rfl, (list, tuple)) else rfl
        cdt = dtl[index] if isinstance(dtl, (list, tuple)) else dtl
        cpns = gwf_to_pns(cgwf, crf, cdt, hw, do_padding, backend)
        pns_list.append(cpns)
        pns_max.append(float(np.max(np.linalg.norm(cpns, axis=1))))

    ind_max = int(np.argmax(pns_max))
    try:
        pnsl = np.stack(pns_list, axis=2)
    except ValueError:
        pnsl = pns_list
    return pnsl, ind_max


def gwf_to_pns_random_rotation(
    gwf,
    rf=None,
    dt: float = 1e-3,
    hw: Hardware | None = None,
    do_padding: bool = True,
    n: int = 1000,
    backend: str = "auto",
    rng=None,
):
    """Brute-force random rotation search for the worst PNS orientation."""

    gwf_arr = _as_2d_waveform(gwf)
    if gwf_arr.shape[1] != 3:
        raise ValueError("random rotation search requires an nx3 waveform")

    rotations = rotmat_random(n, rng=rng)
    if n == 1:
        rotations = rotations[:, :, None]

    pns_max = np.empty(n, dtype=np.float64)
    for index in range(n):
        rotated = gwf_arr @ rotations[:, :, index]
        cpns = gwf_to_pns(rotated, rf, dt, hw, do_padding, backend)
        pns_max[index] = np.max(np.linalg.norm(cpns, axis=1))

    ind_max = int(np.argmax(pns_max))
    rworst = rotations[:, :, ind_max]
    pns = gwf_to_pns(gwf_arr @ rworst, rf, dt, hw, do_padding, backend)
    return pns, rworst


safe_pns_model = pns_model
safe_gwf_to_pns = gwf_to_pns
safe_gwfl_to_pns = gwfl_to_pns
safe_gwf_to_pns_random_rotation = gwf_to_pns_random_rotation
