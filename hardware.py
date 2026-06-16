"""Hardware parameter parsing and validation for the SAFE model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import re
import warnings

import numpy as np


AXES = ("x", "y", "z")
PARAMETERS = (
    "stim_limit",
    "stim_thresh",
    "tau1",
    "tau2",
    "tau3",
    "a1",
    "a2",
    "a3",
    "g_scale",
)
SHA_PARAMETERS = (
    "tau1",
    "tau2",
    "tau3",
    "a1",
    "a2",
    "a3",
    "stim_limit",
    "stim_thresh",
    "g_scale",
)


@dataclass
class AxisHardware:
    """SAFE model parameters for one gradient axis."""

    tau1: float | None = None
    tau2: float | None = None
    tau3: float | None = None
    a1: float | None = None
    a2: float | None = None
    a3: float | None = None
    stim_limit: float | None = None
    stim_thresh: float | None = None
    g_scale: float | None = None

    def vector(self) -> np.ndarray:
        values = [getattr(self, name) for name in SHA_PARAMETERS]
        if any(value is None for value in values):
            missing = [name for name, value in zip(SHA_PARAMETERS, values) if value is None]
            raise ValueError(f"Axis hardware is missing parameters: {', '.join(missing)}")
        return np.asarray(values, dtype=np.float64)


@dataclass
class Hardware:
    """SAFE model hardware configuration."""

    name: str = ""
    model: str = "Peripheral"
    checksum: str = ""
    dependency: str = ""
    fn_asc: str | None = None
    x: AxisHardware = field(default_factory=AxisHardware)
    y: AxisHardware = field(default_factory=AxisHardware)
    z: AxisHardware = field(default_factory=AxisHardware)

    def parameter_matrix(self, n_axes: int = 3) -> np.ndarray:
        if n_axes < 1 or n_axes > 3:
            raise ValueError("n_axes must be between 1 and 3")
        rows = [getattr(self, axis).vector() for axis in AXES[:n_axes]]
        return np.vstack(rows).astype(np.float64, copy=False)


def example_hw_peripheral() -> Hardware:
    """Return the example peripheral PNS hardware from the MATLAB code."""

    return Hardware(
        name="MP_GPA_EXAMPLE_PNS",
        model="Peripheral",
        checksum="1234567890",
        dependency="",
        x=AxisHardware(
            tau1=0.20,
            tau2=0.03,
            tau3=3.00,
            a1=0.40,
            a2=0.10,
            a3=0.50,
            stim_limit=30.00,
            stim_thresh=24.00,
            g_scale=0.35,
        ),
        y=AxisHardware(
            tau1=1.50,
            tau2=2.50,
            tau3=0.15,
            a1=0.55,
            a2=0.15,
            a3=0.30,
            stim_limit=15.00,
            stim_thresh=12.00,
            g_scale=0.31,
        ),
        z=AxisHardware(
            tau1=2.00,
            tau2=0.12,
            tau3=1.00,
            a1=0.42,
            a2=0.40,
            a3=0.18,
            stim_limit=25.00,
            stim_thresh=20.00,
            g_scale=0.25,
        ),
    )


def example_hw_cardiac() -> Hardware:
    """Return the example cardiac stimulation hardware from the MATLAB code."""

    axis_xy = AxisHardware(
        tau1=3.20,
        tau2=2.00,
        tau3=1.10,
        a1=0.70,
        a2=0.25,
        a3=0.05,
        stim_limit=20.00,
        stim_thresh=10.00,
        g_scale=0.35,
    )
    return Hardware(
        name="MP_GPA_EXAMPLE_CNS",
        model="Cardiac",
        checksum="1234567891",
        dependency="",
        x=axis_xy,
        y=AxisHardware(**axis_xy.__dict__),
        z=AxisHardware(
            tau1=3.20,
            tau2=2.00,
            tau3=1.10,
            a1=0.70,
            a2=0.25,
            a3=0.05,
            stim_limit=13.00,
            stim_thresh=10.00,
            g_scale=0.30,
        ),
    )


def check_hardware(hw: Hardware, verbose: bool = False, raise_on_error: bool = False) -> bool:
    """Validate that a hardware structure has all required parameters."""

    def fail(message: str) -> bool:
        if raise_on_error:
            raise ValueError(message)
        if verbose:
            warnings.warn(message, stacklevel=2)
        return False

    for axis_name in AXES:
        axis = getattr(hw, axis_name)
        for parameter in PARAMETERS:
            if getattr(axis, parameter) is None:
                return fail(f"Hardware specification {axis_name}.{parameter} is empty")

    for axis_name in AXES:
        axis = getattr(hw, axis_name)
        total = float(axis.a1) + float(axis.a2) + float(axis.a3)
        if abs(total - 1.0) > 0.001:
            return fail("Hardware specification a1+a2+a3 must be equal to 1")

    return True


def longest_time_const(hw: Hardware) -> float:
    """Return the longest tau value in milliseconds."""

    values = []
    for axis_name in AXES:
        axis = getattr(hw, axis_name)
        values.extend([axis.tau1, axis.tau2, axis.tau3])
    if any(value is None for value in values):
        raise ValueError("Hardware specification is missing tau parameters")
    return float(max(values))


def safe_hw_lib_fn() -> str:
    """Return the default hardware library file path."""

    return str(Path(__file__).resolve().parent.parent / "safe_hw_lib.mat")


def hardware_to_sha(hw: Hardware) -> str:
    """Return the MATLAB-compatible SHA-256 key for a hardware structure."""

    parts: list[str] = []
    for axis_name in AXES:
        axis = getattr(hw, axis_name)
        for parameter in SHA_PARAMETERS:
            value = getattr(axis, parameter)
            if value is None:
                raise ValueError(f"Hardware specification {axis_name}.{parameter} is empty")
            parts.append(f"{float(value):012.6f}")
    payload = "".join(parts).encode("ascii")
    return hashlib.sha256(payload).hexdigest().upper()


def asc_fn_to_mode(path: str | Path):
    """Infer SAFE parameter format from a Siemens hardware filename."""

    stem = Path(path).stem
    if stem[:6] == "MP_GPA":
        return 0
    if stem[:10] == "MP_GradSys":
        return (1, 2)
    return np.nan


def _mode_to_model_prefix(mode) -> tuple[str, str]:
    if mode in (0, "none"):
        return "Peripheral", ""
    if mode in (1, "PNS"):
        return "Peripheral", ".PNS."
    if mode in (2, "CarNS"):
        return "Cardiac", ".CarNS."
    raise ValueError("Mode not recognized")


def _parse_number(text: str) -> float | None:
    match = re.search(
        r"[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eEdD][-+]?\d+)?|[-+]?(?:inf|nan)",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return float(match.group(0).replace("D", "e").replace("d", "e"))


def _find_all_after(haystack: str, needle: str) -> list[int]:
    starts: list[int] = []
    position = 0
    while True:
        index = haystack.find(needle, position)
        if index < 0:
            return starts
        starts.append(index + len(needle))
        position = index + 1


def safe_hw_from_asc(
    fn_asc: str | Path,
    verbose: bool = False,
    mode: int | str = "auto",
) -> Hardware:
    """Read SAFE hardware parameters from a Siemens ``.asc`` file.

    For newer ``MP_GradSys`` files, pass ``mode='PNS'``/``1`` or
    ``mode='CarNS'``/``2`` explicitly.
    """

    path = Path(fn_asc)
    if mode in (-1, "auto", None):
        inferred = asc_fn_to_mode(path)
        if isinstance(inferred, tuple):
            raise ValueError(
                "Auto mode is ambiguous for this file; pass mode='PNS' or mode='CarNS'"
            )
        mode = inferred

    model, prefix = _mode_to_model_prefix(mode)
    hw = Hardware(name=path.stem, model=model, fn_asc=str(path))

    original = path.read_text()
    compact = "".join(original.split())
    compact_lower = compact.lower()

    entries = [
        ("checksum=", "checksum", ""),
        ("$INCLUDE", "dependency", ""),
        ("GScaleFactorX=", "x", "g_scale"),
        ("GScaleFactorY=", "y", "g_scale"),
        ("GScaleFactorZ=", "z", "g_scale"),
        (prefix + "flgSWDStimulationLimitX=", "x", "stim_limit"),
        (prefix + "flgSWDStimulationLimitY=", "y", "stim_limit"),
        (prefix + "flgSWDStimulationLimitZ=", "z", "stim_limit"),
        (prefix + "flgSWDStimulationThresholdX=", "x", "stim_thresh"),
        (prefix + "flgSWDStimulationThresholdY=", "y", "stim_thresh"),
        (prefix + "flgSWDStimulationThresholdZ=", "z", "stim_thresh"),
        (prefix + "flgSWDTauX[0]=", "x", "tau1"),
        (prefix + "flgSWDTauX[1]=", "x", "tau2"),
        (prefix + "flgSWDTauX[2]=", "x", "tau3"),
        (prefix + "flgSWDTauY[0]=", "y", "tau1"),
        (prefix + "flgSWDTauY[1]=", "y", "tau2"),
        (prefix + "flgSWDTauY[2]=", "y", "tau3"),
        (prefix + "flgSWDTauZ[0]=", "z", "tau1"),
        (prefix + "flgSWDTauZ[1]=", "z", "tau2"),
        (prefix + "flgSWDTauZ[2]=", "z", "tau3"),
        (prefix + "flgSWDAX[0]=", "x", "a1"),
        (prefix + "flgSWDAX[1]=", "x", "a2"),
        (prefix + "flgSWDAX[2]=", "x", "a3"),
        (prefix + "flgSWDAY[0]=", "y", "a1"),
        (prefix + "flgSWDAY[1]=", "y", "a2"),
        (prefix + "flgSWDAY[2]=", "y", "a3"),
        (prefix + "flgSWDAZ[0]=", "z", "a1"),
        (prefix + "flgSWDAZ[1]=", "z", "a2"),
        (prefix + "flgSWDAZ[2]=", "z", "a3"),
    ]

    for pattern, axis_name, parameter in entries:
        starts = _find_all_after(compact_lower, pattern.lower())

        if pattern == "checksum=":
            if starts:
                match = re.search(r"\d+", compact_lower[starts[0] :])
                hw.checksum = match.group(0) if match else ""
            continue

        if pattern == "$INCLUDE":
            if starts:
                match = re.search(r"\w+", compact[starts[0] :])
                hw.dependency = match.group(0) if match else ""
            continue

        if pattern in ("GScaleFactorX=", "GScaleFactorY=", "GScaleFactorZ="):
            values = [_parse_number(compact_lower[start:]) for start in starts]
            values = [value for value in values if value is not None]
            value = None
            if values:
                if any(value != values[0] for value in values):
                    raise ValueError(
                        "Several scale factors were found and the correct one cannot be determined"
                    )
                value = values[0]
            setattr(getattr(hw, axis_name), parameter, value)
            continue

        if len(starts) > 1:
            raise ValueError(
                "The string matching was not unique; try using explicit mode 1 or 2"
            )
        value = _parse_number(compact_lower[starts[0] :]) if starts else None
        setattr(getattr(hw, axis_name), parameter, value)

    if hw.dependency:
        warnings.warn(
            f"Reading PNS parameters from other system ({hw.name} is based on {hw.dependency})",
            stacklevel=2,
        )
        dependency_path = path.with_name(hw.dependency + path.suffix)
        dependency_hw = safe_hw_from_asc(dependency_path, verbose=verbose, mode=mode)
        hw = merge_if_not_empty(hw, dependency_hw)

    if verbose:
        try:
            verify_hardware(hw)
            check_hardware(hw, verbose=True)
        except Exception as exc:  # pragma: no cover - diagnostic parity with MATLAB
            print(exc)

    return hw


def merge_if_not_empty(hw: Hardware, hwdep: Hardware) -> Hardware:
    """Merge axis parameters from ``hwdep`` when they are not ``None``."""

    for axis_name in AXES:
        target = getattr(hw, axis_name)
        source = getattr(hwdep, axis_name)
        for parameter in PARAMETERS:
            value = getattr(source, parameter)
            if value is not None:
                setattr(target, parameter, value)
    return hw


def _matlab_cell_strings(array) -> list[str]:
    values = np.ravel(array)
    out: list[str] = []
    for value in values:
        if isinstance(value, np.ndarray):
            if value.dtype.kind in {"U", "S"}:
                out.append("".join(np.ravel(value).astype(str)).strip())
            elif value.size == 1:
                out.append(str(value.item()))
            else:
                out.append(str(value))
        else:
            out.append(str(value))
    return out


def verify_hardware(hw: Hardware, fn_lib: str | Path | None = None, verbose: bool = True):
    """Compare a hardware SHA against ``safe_hw_lib.mat``.

    Returns ``(name, variant, sha)`` if found, otherwise ``(None, None, sha)``.
    """

    if fn_lib is None:
        fn_lib = safe_hw_lib_fn()
    fn_lib = Path(fn_lib)

    sha = hardware_to_sha(hw)
    if not fn_lib.exists():
        if verbose:
            print("Hardware library file not found")
        return None, None, sha

    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required to read safe_hw_lib.mat") from exc

    data = loadmat(fn_lib)
    sha_l = _matlab_cell_strings(data["sha_l"])
    name_l = _matlab_cell_strings(data["name_l"])
    var_l = np.ravel(data["var_l"]).astype(int)

    try:
        index = sha_l.index(sha)
    except ValueError:
        if verbose:
            print("Hardware does not match any in the library!")
        return None, None, sha

    name = name_l[index]
    variant = int(var_l[index])
    if verbose:
        print(
            "Hardware spec matches library: "
            f"{name} (variant {variant} for \"{hw.model}\" stimulation model "
            f"(SHA: {sha[:10]}...))"
        )
    return name, variant, sha


safe_example_hw_peripheral = example_hw_peripheral
safe_example_hw_cardiac = example_hw_cardiac
safe_hw_check = check_hardware
safe_hw_to_sha = hardware_to_sha
safe_longest_time_const = longest_time_const
safe_asc_fn_to_mode = asc_fn_to_mode
safe_hw_mergeIfNotEmpty = merge_if_not_empty
safe_hw_verify = verify_hardware
