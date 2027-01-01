"""Equations of motion for an ideal double pendulum.

Two point masses on massless rods, swinging in a plane with no friction.
Angles are in radians, measured from hanging straight down. All units are SI.

A state is an array whose first axis is [theta1, omega1, theta2, omega2]. Any
further axes are independent pendulums, so many can be simulated in one call.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pendulum:
    m1: float = 1.0  # upper mass [kg]
    m2: float = 1.0  # lower mass [kg]
    l1: float = 1.0  # upper rod [m]
    l2: float = 1.0  # lower rod [m]
    g: float = 9.81  # gravity [m/s^2]

    def derivative(self, state):
        """Time derivative of the state, from the Euler-Lagrange equations.

        The two equations are linear in the angular accelerations, so they are
        solved by hand here. test_pendulum.py checks this against SymPy.
        """
        th1, w1, th2, w2 = state
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g
        s, c = np.sin(th1 - th2), np.cos(th1 - th2)
        total = m1 + m2
        den = m1 + m2 * s**2  # always positive, so there is no singularity

        a1 = (
            m2 * g * np.sin(th2) * c
            - m2 * s * (l1 * w1**2 * c + l2 * w2**2)
            - total * g * np.sin(th1)
        ) / (l1 * den)
        a2 = (
            total * (l1 * w1**2 * s - g * np.sin(th2) + g * np.sin(th1) * c)
            + m2 * l2 * w2**2 * s * c
        ) / (l2 * den)
        return np.array([w1, a1, w2, a2])

    def energy(self, state):
        """Total energy [J]. It should stay constant, so it measures solver error."""
        th1, w1, th2, w2 = state
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g
        v1_sq = (l1 * w1) ** 2
        v2_sq = v1_sq + (l2 * w2) ** 2 + 2 * l1 * l2 * w1 * w2 * np.cos(th1 - th2)
        kinetic = 0.5 * m1 * v1_sq + 0.5 * m2 * v2_sq
        potential = -(m1 + m2) * g * l1 * np.cos(th1) - m2 * g * l2 * np.cos(th2)
        return kinetic + potential

    def positions(self, state):
        """Cartesian positions (x1, y1, x2, y2) of the two masses [m]."""
        th1, _, th2, _ = state
        x1, y1 = self.l1 * np.sin(th1), -self.l1 * np.cos(th1)
        return x1, y1, x1 + self.l2 * np.sin(th2), y1 - self.l2 * np.cos(th2)


def release(angle_deg):
    """State for a pendulum released at rest, with the lower rod hanging down."""
    th1 = np.radians(np.asarray(angle_deg, dtype=float))
    zero = np.zeros_like(th1)
    return np.array([th1, zero, zero, zero])


def rk4_step(f, state, dt):
    """One step of the classic fourth-order Runge-Kutta method."""
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(pendulum, state, duration, dt=0.01, substeps=5):
    """Integrate and return (times, states), saved every dt seconds."""
    steps = round(duration / dt)
    out = np.empty((steps + 1,) + np.shape(state))
    out[0] = state
    for i in range(steps):
        for _ in range(substeps):
            state = rk4_step(pendulum.derivative, state, dt / substeps)
        out[i + 1] = state
    return np.arange(steps + 1) * dt, out
