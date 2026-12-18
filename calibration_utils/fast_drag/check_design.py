"""Offline numerical checks: python -m calibration_utils.fast_drag.check_design"""
import unittest
import numpy as np
from scipy.integrate import quad_vec
from .basis import basis_fourier, envelope_and_derivative
from .design import paper_hyperparameters, solve_fast_coefficients, spectral_cost_matrix
from .sampled_waveforms import drag_fast_pulse_waveforms


class FastChecks(unittest.TestCase):
    def test_hyperparameters(self):
        h = paper_hyperparameters(-182e6)
        np.testing.assert_allclose([h.ef_low_hz, h.ef_high_hz, h.cutoff_hz], [172.9e6,191.1e6,364e6])
        self.assertEqual((h.weight_ratio,h.n_terms),(5,4))
        self.assertEqual(paper_hyperparameters(182e6,"P").weight_ratio,100)

    def test_fourier_against_time_integral(self):
        for f in (0., 1., 2., 2.15):
            numerical = quad_vec(lambda t: (1-np.cos(2*np.pi*np.arange(1,5)*t))*np.exp(-2j*np.pi*f*t),0,1)[0]
            np.testing.assert_allclose(basis_fourier(f,1,4), numerical, atol=1e-12)

    def test_cost_against_independent_tail_integral(self):
        h = paper_hyperparameters(182e6)
        T = 32e-9
        def gram(x):
            g = basis_fourier(x,1,4)
            return np.real(np.outer(g,g.conj()))
        ef = quad_vec(gram,h.ef_low_hz*T,h.ef_high_hz*T,epsabs=1e-12)[0]
        # Direct numerical improper integral is only a cross-check, not production.
        tail = quad_vec(gram,h.cutoff_hz*T,np.inf,epsabs=1e-11,limit=10000)[0]
        np.testing.assert_allclose(spectral_cost_matrix(T,h),5*ef+tail,rtol=1e-7,atol=2e-11)

    def test_constraint_and_minimum(self):
        for T in (6.25e-9, 16e-9, 32e-9):
            h=paper_hyperparameters(182e6)
            c=solve_fast_coefficients(T,h)
            A=spectral_cost_matrix(T,h)
            self.assertAlmostEqual(c.sum(),1)
            np.testing.assert_allclose(A@c,np.full(4,(A@c).mean()),rtol=1e-6,atol=1e-12)
            self.assertLessEqual(c@A@c, A[0,0]+1e-12)
            shape,deriv=envelope_and_derivative(np.array([0.,T]),T,c)
            np.testing.assert_allclose(shape,0,atol=1e-12)
            np.testing.assert_allclose(deriv,0,atol=1e-4)

    def test_sampling_and_drag(self):
        args=dict(amplitude=.2,length=32,coefficients=[1.],alpha=-.44,anharmonicity=182e6)
        I,Q=drag_fast_pulse_waveforms(**args)
        t=np.arange(32)*1e-9
        np.testing.assert_allclose(I,.2*(1-np.cos(2*np.pi*t/32e-9)),atol=1e-14)
        np.testing.assert_allclose(Q,-.44*.2*np.sin(2*np.pi*t/32e-9)/(32e-9*182e6),atol=1e-14)
        I2,Q2=drag_fast_pulse_waveforms(**args,sampling_rate=2e9)
        self.assertEqual(len(I2),64)
        with self.assertRaises(ValueError):
            drag_fast_pulse_waveforms(**{**args,"coefficients":[]})


if __name__ == "__main__":
    unittest.main()
