import math
import unittest

import numpy as np

from safe_pns_prediction import (
    check_hardware,
    example_gwf,
    example_hw_cardiac,
    example_hw_peripheral,
    gwf_to_pns,
    gwf_trapezoid,
    hardware_to_sha,
    pns_model,
)
from safe_pns_prediction.model import NUMBA_AVAILABLE


class SafePnsPredictionTest(unittest.TestCase):
    def test_example_hardware_sha_matches_matlab(self):
        hw = example_hw_peripheral()

        self.assertTrue(check_hardware(hw))
        self.assertEqual(
            hardware_to_sha(hw),
            "818F4032306298B04C11679074CC04E5931B47C4AEB117E8F663EBB8C0BCC1AE",
        )

    def test_cardiac_hardware_is_valid(self):
        self.assertTrue(check_hardware(example_hw_cardiac()))

    def test_example_waveform_matches_matlab_reference(self):
        gwf, rf, dt = example_gwf()
        hw = example_hw_peripheral()

        pns, result = gwf_to_pns(gwf, rf, dt, hw, do_padding=True, backend="scipy", return_result=True)

        self.assertEqual(pns.shape, (90, 3))
        self.assertEqual(result.gwf.shape, (91, 3))
        self.assertEqual(result.rf.shape, (91,))
        self.assertTrue(np.allclose(result.dgdt[13], [1.488, -16.6, 3.096], atol=1e-12))

        expected_samples = {
            0: [0.0, 0.0, 0.0],
            1: [0.0, 0.0, 0.0],
            13: [1.02423751466431, 29.8211305391585, 2.88126667054941],
            14: [0.962784224103398, 31.4729634181202, 2.66485909978506],
            39: [7.27705887614084, 29.2768392315294, 43.4233833537317],
            75: [0.251625242622615, 2.01306456047101, 0.774207132028678],
            89: [0.0768049535059759, 0.206362039366541, 0.00595865231452127],
        }
        for index, expected in expected_samples.items():
            self.assertTrue(np.allclose(pns[index], expected, rtol=1e-12, atol=1e-12))

        self.assertTrue(math.isclose(np.max(np.linalg.norm(pns, axis=1)), 85.51606922872624, rel_tol=1e-12))
        self.assertTrue(
            np.allclose(
                np.max(np.abs(pns), axis=0),
                [19.443791322937358, 84.821811730919393, 43.522936746214697],
                rtol=1e-12,
                atol=1e-12,
            )
        )

    @unittest.skipUnless(NUMBA_AVAILABLE, "numba is not installed")
    def test_numba_backend_matches_scipy_backend(self):
        gwf, rf, dt = example_gwf()
        hw = example_hw_peripheral()

        scipy_pns = gwf_to_pns(gwf, rf, dt, hw, backend="scipy")
        numba_pns = gwf_to_pns(gwf, rf, dt, hw, backend="numba")

        self.assertTrue(np.array_equal(scipy_pns, numba_pns))

    @unittest.skipUnless(NUMBA_AVAILABLE, "numba is not installed")
    def test_numba_axis_model_matches_scipy_axis_model(self):
        gwf, _, dt = example_gwf()
        hw = example_hw_peripheral()
        dgdt = np.diff(gwf[:, 1]) / dt

        scipy_axis = pns_model(dgdt, dt, hw.y, backend="scipy")
        numba_axis = pns_model(dgdt, dt, hw.y, backend="numba")

        self.assertTrue(np.array_equal(scipy_axis, numba_axis))

    def test_trapezoid_shape(self):
        wf, n_ramp = gwf_trapezoid(25e-3, 200.0, 1e-5, 50)

        self.assertEqual(wf.shape, (50,))
        self.assertGreater(n_ramp, 0)
        self.assertTrue(np.all(np.isfinite(wf)))


if __name__ == "__main__":
    unittest.main()
