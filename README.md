# PySAFE — SAFE PNS prediction in Python

Prediction of peripheral and cardiac nerve stimulation for MRI gradient
waveforms, using the SAFE model.

This is a Python port of the SAFE PNS prediction MATLAB implementation by
**Filip Szczepankiewicz and Thomas Witzel**
([safe_pns_prediction](https://github.com/filip-szczepankiewicz/safe_pns_prediction)).
The model, its hardware handling and its reference behavior are theirs; this
repository re-implements them in Python and adds alternative compute backends.

## What this port adds

- **NumPy/SciPy backend** — the default, vectorized implementation.
- **Numba backend** — JIT-compiled evaluation for workloads that call the model
  many thousands of times, such as per-line optimization over a k-space
  trajectory, where the SciPy path dominates runtime.

The Numba backend is optional. Without it, the package runs on NumPy and SciPy
alone and produces the same results.

## Install

```bash
pip install .              # NumPy/SciPy
pip install ".[numba]"     # with the Numba backend
pip install ".[plot]"      # with matplotlib plotting helpers
```

## Use

```python
from safe_pns_prediction import (
    example_gwf,
    example_hw_peripheral,
    gwf_to_pns,
)

hw = example_hw_peripheral()
gwf, rf, dt = example_gwf()
pns = gwf_to_pns(gwf, rf=rf, dt=dt, hw=hw)
```

See the [user guide](USER_GUIDE.md) for input units, scanner hardware files,
padding, backends, plotting, batch evaluation, and orientation searches.

MATLAB-style aliases (`safe_gwf_to_pns`, `safe_hw_from_asc`, …) are exported
alongside the Python names, so code translated from the original scripts keeps
working.

## Hardware specifications

Scanner SAFE model parameters live in `MP_GPA*.asc` files. **They are
confidential and are not distributed here**, matching the upstream project's
position. Supply your own, or request them through the
[MAGNETOM forum](https://www.magnetom.net/t/safe-peripheral-nerve-stimulation-prediction-in-matlab/4681).
`.asc` files are git-ignored in this repository so they cannot be committed by
accident.

The bundled `example_hw_peripheral()` and `example_hw_cardiac()` models are the
upstream example configurations, not real scanner data.

## Accuracy

As stated upstream: this code may be inaccurate, and results should be
interpreted with care. It is a prediction tool, not a safety certification.

## Tests

```bash
python -m pytest
```

The suite checks the ported model against reference values from the MATLAB
implementation, including the hardware SHA and, when Numba is installed,
agreement between the two backends.

## Credit and license

Original MATLAB implementation © 2018 Filip Szczepankiewicz and Thomas Witzel
(Lund University; Brigham and Women's Hospital, Harvard Medical School,
Massachusetts General Hospital). Debugging of the "1/pi error" and the Java-based
SHA is credited upstream to Maxim Zaitsev.

Python port and Numba backend © 2025 Marco Barbieri.

Released under the BSD 3-Clause License — see [LICENSE](LICENSE). The original
authors do not endorse this port; the attribution above is a statement of
provenance only.
