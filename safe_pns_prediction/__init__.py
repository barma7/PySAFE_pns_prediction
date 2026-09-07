"""Python implementation of the SAFE PNS prediction model.

A port of the SAFE PNS prediction MATLAB code by Filip Szczepankiewicz and
Thomas Witzel (https://github.com/filip-szczepankiewicz/safe_pns_prediction),
with NumPy/SciPy and Numba backends added.

Copyright (c) 2018, Filip Szczepankiewicz and Thomas Witzel
Copyright (c) 2025, Marco Barbieri
Released under the BSD 3-Clause License; see LICENSE.
"""

from .hardware import (
    AxisHardware,
    Hardware,
    asc_fn_to_mode,
    check_hardware,
    example_hw_cardiac,
    example_hw_peripheral,
    hardware_to_sha,
    longest_time_const,
    merge_if_not_empty,
    safe_asc_fn_to_mode,
    safe_example_hw_cardiac,
    safe_example_hw_peripheral,
    safe_hw_check,
    safe_hw_from_asc,
    safe_hw_lib_fn,
    safe_hw_mergeIfNotEmpty,
    safe_hw_to_sha,
    safe_hw_verify,
    safe_longest_time_const,
    verify_hardware,
)
from .model import (
    PNSResult,
    gwf_to_pns,
    gwf_to_pns_random_rotation,
    gwfl_to_pns,
    pns_model,
    safe_gwf_to_pns,
    safe_gwf_to_pns_random_rotation,
    safe_gwfl_to_pns,
    safe_pns_model,
)
from .waveforms import (
    example_gwf,
    gwf_epi,
    gwf_trapezoid,
    rotmat_random,
    safe_example_gwf,
    safe_gwf_epi,
    safe_gwf_trapezoid,
    safe_rotmat_random,
)
from .plotting import safe_plot

__all__ = [
    "AxisHardware",
    "Hardware",
    "PNSResult",
    "asc_fn_to_mode",
    "check_hardware",
    "example_gwf",
    "example_hw_cardiac",
    "example_hw_peripheral",
    "gwf_epi",
    "gwf_to_pns",
    "gwf_to_pns_random_rotation",
    "gwf_trapezoid",
    "gwfl_to_pns",
    "hardware_to_sha",
    "longest_time_const",
    "merge_if_not_empty",
    "pns_model",
    "rotmat_random",
    "safe_asc_fn_to_mode",
    "safe_example_gwf",
    "safe_example_hw_cardiac",
    "safe_example_hw_peripheral",
    "safe_gwf_epi",
    "safe_gwf_to_pns",
    "safe_gwf_to_pns_random_rotation",
    "safe_gwf_trapezoid",
    "safe_gwfl_to_pns",
    "safe_hw_check",
    "safe_hw_from_asc",
    "safe_hw_lib_fn",
    "safe_hw_mergeIfNotEmpty",
    "safe_hw_to_sha",
    "safe_hw_verify",
    "safe_longest_time_const",
    "safe_pns_model",
    "safe_plot",
    "safe_rotmat_random",
    "verify_hardware",
]
