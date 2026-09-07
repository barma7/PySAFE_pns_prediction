# PySAFE PNS Prediction User Guide

PySAFE predicts peripheral or cardiac nerve stimulation from MRI gradient
waveforms with the SAFE model. This guide covers installation, waveform and
hardware inputs, prediction workflows, plotting, backend selection, and common
errors.

> [!CAUTION]
> PySAFE is a prediction tool, not a safety certification system. Model output
> can be inaccurate. Do not use it as the sole basis for scanner safety or
> regulatory decisions.

## Requirements and installation

PySAFE requires Python 3.10 or newer. Install from the repository root:

```bash
pip install .
```

Optional features:

```bash
pip install ".[numba]"  # JIT-compiled backend
pip install ".[plot]"   # Matplotlib plotting helper
pip install ".[dev]"    # Test dependency
```

For development, use an editable install:

```bash
pip install -e ".[numba,plot,dev]"
python -m pytest
```

## Quick start

The bundled example uses demonstration hardware parameters, not scanner
parameters:

```python
import numpy as np

from safe_pns_prediction import (
    example_gwf,
    example_hw_peripheral,
    gwf_to_pns,
)

gwf, rf, dt = example_gwf()
hw = example_hw_peripheral()

pns, result = gwf_to_pns(
    gwf,
    rf=rf,
    dt=dt,
    hw=hw,
    return_result=True,
)

combined_pns = np.linalg.norm(pns, axis=1)
print(f"Peak predicted stimulation: {combined_pns.max():.1f}%")
print(f"Backend: {result.backend}")
```

`pns` contains one predicted stimulation trace per input gradient axis. A
common summary is the Euclidean norm across axes, as shown above. PySAFE
reports relative stimulation in percent and does not apply a pass/fail rule.

## Input conventions

### Gradient waveform

`gwf_to_pns` accepts either:

- a one-dimensional array for one gradient axis; or
- an `n x 1`, `n x 2`, or `n x 3` array, with columns ordered X, Y, Z.

Gradient amplitudes must be in **T/m**. Sample spacing `dt` must be in
**seconds** and must be constant throughout one waveform.

The model differentiates adjacent gradient samples, so an unpadded waveform
with `n` gradient samples produces `n - 1` PNS samples.

### RF sign vector

`rf` must contain one value per gradient sample. It is retained in
`PNSResult` for compatibility with the original MATLAB interface but is not
used by the current SAFE calculation. If omitted, PySAFE supplies an array of
ones.

### Padding

`do_padding=True` is the default. PySAFE adds zeros before and after the
waveform based on the longest hardware time constant. This includes the
initial gradient transition and lets the modeled response decay after the
input ends. Set `do_padding=False` only when surrounding samples are already
represented or exact unpadded length is required.

## Predict a custom waveform

`gwf_trapezoid` creates a one-axis trapezoid. Build a three-axis array before
calling the model:

```python
import numpy as np

from safe_pns_prediction import (
    example_hw_peripheral,
    gwf_to_pns,
    gwf_trapezoid,
)

dt = 10e-6
gx, n_ramp = gwf_trapezoid(
    gamp=25e-3,   # T/m
    slew=200.0,   # T/m/s
    dt=dt,
    n_samp=400,
)
gwf = np.column_stack((gx, np.zeros_like(gx), np.zeros_like(gx)))

pns = gwf_to_pns(
    gwf,
    dt=dt,
    hw=example_hw_peripheral(),
    backend="auto",
)
peak = np.linalg.norm(pns, axis=1).max()
print(f"Peak predicted stimulation: {peak:.1f}%")
```

`gwf_epi()` provides an EPI-like example and returns
`gwf, rf, dt, time`.

## Use scanner hardware parameters

SAFE parameters normally come from Siemens `MP_GPA*.asc` or
`MP_GradSys*.asc` files. These files can be confidential and are deliberately
excluded from this repository. Keep them outside version control.

Older `MP_GPA` files have one unambiguous parameter layout:

```python
from safe_pns_prediction import check_hardware, safe_hw_from_asc

hw = safe_hw_from_asc("MP_GPA_my_scanner.asc")
check_hardware(hw, raise_on_error=True)
```

Newer `MP_GradSys` files contain more than one stimulation model. Select one
explicitly:

```python
from safe_pns_prediction import safe_hw_from_asc

pns_hw = safe_hw_from_asc("MP_GradSys_my_scanner.asc", mode="PNS")
cardiac_hw = safe_hw_from_asc("MP_GradSys_my_scanner.asc", mode="CarNS")
```

If an ASC file contains an `$INCLUDE` dependency, PySAFE looks for the
dependency beside the original file and merges its non-empty axis parameters.

Validate and fingerprint loaded hardware:

```python
from safe_pns_prediction import check_hardware, hardware_to_sha

check_hardware(pns_hw, raise_on_error=True)
print(hardware_to_sha(pns_hw))
```

`verify_hardware(hw, fn_lib=...)` can compare the fingerprint with a MATLAB
`safe_hw_lib.mat` file. The library is not bundled; without it, verification
returns no match plus the calculated SHA.

## Inspect full calculation data

Use `return_result=True` to receive both the PNS array and a `PNSResult`:

```python
pns, result = gwf_to_pns(
    gwf,
    dt=dt,
    hw=hw,
    return_result=True,
)

print(result.pns.shape)
print(result.gwf.shape)   # padded waveform when padding is enabled
print(result.rf.shape)    # padded RF vector
print(result.dgdt.shape)  # slew rate in T/m/s
print(result.dt)
print(result.backend)
```

The result also retains the validated `Hardware` object in `result.hw`.

## Plot a prediction

Install the `plot` extra, then use `safe_plot`:

```python
import matplotlib.pyplot as plt

from safe_pns_prediction import safe_plot

safe_plot(pns, dt=dt)
plt.show()
```

The plot shows each axis and the combined vector norm. When `dt` is supplied,
the horizontal axis is in milliseconds.

## Choose a compute backend

Pass `backend` to `gwf_to_pns`, `gwfl_to_pns`,
`gwf_to_pns_random_rotation`, or `pns_model`:

- `"auto"` uses Numba when installed and SciPy otherwise.
- `"numba"` requests the optional JIT-compiled backend and raises
  `ImportError` when Numba is unavailable.
- `"scipy"` uses `scipy.signal.lfilter`.
- `"numpy"` uses the built-in NumPy calculation loop.

Numba has compilation overhead on its first call. It is most useful when the
model is evaluated repeatedly, such as inside trajectory optimization.

## Evaluate multiple waveforms

`gwfl_to_pns` evaluates a sequence and returns the zero-based index with the
largest combined peak:

```python
from safe_pns_prediction import gwfl_to_pns

pns_values, worst_index = gwfl_to_pns(
    gwfl=[gwf_a, gwf_b],
    rfl=[rf_a, rf_b],
    dtl=[dt_a, dt_b],
    hw=hw,
)
```

When output shapes match, `pns_values` is stacked along axis 2. Otherwise it is
a list of arrays.

## Search gradient orientations

`gwf_to_pns_random_rotation` performs a brute-force random search for a
high-stimulation orientation. Input must have exactly three axes:

```python
import numpy as np

from safe_pns_prediction import gwf_to_pns_random_rotation

rng = np.random.default_rng(1234)
pns_worst, rotation = gwf_to_pns_random_rotation(
    gwf,
    rf=rf,
    dt=dt,
    hw=hw,
    n=1000,
    rng=rng,
)
```

Provide a seeded generator for reproducible searches. The result is the worst
sampled orientation, not a proof of the global maximum.

## Low-level single-axis model

Use `pns_model` when slew rate is already available:

```python
import numpy as np

from safe_pns_prediction import pns_model

dgdt_x = np.diff(gwf[:, 0]) / dt  # T/m/s
pns_x = pns_model(dgdt_x, dt, hw.x)
```

This function accepts one axis only. Hardware time constants are stored in
milliseconds; `dt` remains in seconds.

## MATLAB-compatible names

The package exports MATLAB-style aliases for translated scripts, including:

| Python name | MATLAB-style alias |
| --- | --- |
| `gwf_to_pns` | `safe_gwf_to_pns` |
| `gwfl_to_pns` | `safe_gwfl_to_pns` |
| `gwf_to_pns_random_rotation` | `safe_gwf_to_pns_random_rotation` |
| `pns_model` | `safe_pns_model` |
| `example_gwf` | `safe_example_gwf` |
| `gwf_trapezoid` | `safe_gwf_trapezoid` |
| `gwf_epi` | `safe_gwf_epi` |
| `check_hardware` | `safe_hw_check` |
| `hardware_to_sha` | `safe_hw_to_sha` |

Aliases behave identically to their Python-named functions. Returned indices
are Python-style and therefore zero-based.

## Common errors

`hw must be provided`
: Pass a `Hardware` object through `hw=...`.

`rf must have the same number of samples as gwf`
: Supply one RF value per gradient sample or omit `rf`.

`Auto mode is ambiguous for this file`
: An `MP_GradSys` file was detected. Pass `mode="PNS"` or `mode="CarNS"`.

`Numba backend requested but numba is not available`
: Install `.[numba]` or use `backend="scipy"`.

`Hardware specification ... is empty`
: Required ASC values were absent or not parsed. Confirm file type, selected
  mode, and any `$INCLUDE` dependency path.

Unexpected waveform length
: Padding changes the number of samples. Inspect `result.gwf` and
  `result.dgdt`, or set `do_padding=False` when appropriate.

## Reproducibility checklist

Record these items with each reported prediction:

- PySAFE version and compute backend;
- hardware SHA from `hardware_to_sha(hw)`;
- gradient units and axis order;
- `dt` in seconds;
- padding setting;
- aggregation method, such as peak vector norm; and
- random seed and sample count for orientation searches.

## License and attribution

PySAFE is a Python port of the SAFE PNS prediction MATLAB implementation by
Filip Szczepankiewicz and Thomas Witzel. See [README.md](README.md) for full
credit and [LICENSE](LICENSE) for BSD 3-Clause terms.
