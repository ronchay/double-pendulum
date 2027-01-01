"""Checks that the physics and the exponents are right. Run with: pytest"""

import numpy as np
import pytest
import sympy as sp

from lyapunov import largest_exponent, peak_growth_rate
from pendulum import Pendulum, release, simulate


def test_equations_match_the_lagrangian():
    """Derive the accelerations symbolically and compare at random states."""
    t = sp.symbols("t")
    m1, m2, l1, l2, g = sp.symbols("m1 m2 l1 l2 g", positive=True)
    th1, th2 = sp.Function("th1")(t), sp.Function("th2")(t)
    x1, y1 = l1 * sp.sin(th1), -l1 * sp.cos(th1)
    x2, y2 = x1 + l2 * sp.sin(th2), y1 - l2 * sp.cos(th2)
    speed_sq = lambda x, y: x.diff(t) ** 2 + y.diff(t) ** 2
    L = m1 * speed_sq(x1, y1) / 2 + m2 * speed_sq(x2, y2) / 2 - g * (m1 * y1 + m2 * y2)
    A1, A2, W1, W2, Q1, Q2 = sp.symbols("A1 A2 W1 W2 Q1 Q2")
    swap = [(th1.diff(t, 2), A1), (th2.diff(t, 2), A2), (th1.diff(t), W1),
            (th2.diff(t), W2), (th1, Q1), (th2, Q2)]
    residual = [(L.diff(q.diff(t)).diff(t) - L.diff(q)).subs(swap) for q in (th1, th2)]
    check = sp.lambdify((A1, A2, Q1, W1, Q2, W2, m1, m2, l1, l2, g), residual)

    rng = np.random.default_rng(0)
    for _ in range(50):
        p = Pendulum(*rng.uniform(0.5, 2, 4), 9.81)
        state = rng.uniform(-3, 3, 4)
        _, a1, _, a2 = p.derivative(state)
        assert np.allclose(check(a1, a2, *state, p.m1, p.m2, p.l1, p.l2, p.g), 0, atol=1e-9)


def test_energy_is_conserved():
    p = Pendulum()
    _, s = simulate(p, release(135), 50)
    e = np.array([p.energy(x) for x in s])
    assert np.abs(e - e[0]).max() < 1e-4


def test_small_swings_match_theory():
    """For equal masses and rods, the slow mode has omega^2 = (2 - sqrt 2) g / l."""
    p = Pendulum()
    a = 1e-4
    start = np.array([a, 0, a * np.sqrt(2), 0])
    t, s = simulate(p, start, 10)
    expected = a * np.cos(np.sqrt((2 - np.sqrt(2)) * p.g) * t)
    assert np.allclose(s[:, 0], expected, atol=1e-8)


def test_reproduces_the_paper():
    """The paper reports 3.0654 for a 90 degree release."""
    assert peak_growth_rate(Pendulum(), 90.0) == pytest.approx(3.0654, abs=0.01)


def test_exponent_separates_order_from_chaos():
    small, large = largest_exponent(Pendulum(), np.array([10.0, 130.0]), duration=300)
    assert abs(small) < 0.05
    assert large > 0.5
