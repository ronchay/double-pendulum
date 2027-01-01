"""Two ways to put a number on chaos.

The largest Lyapunov exponent is the average rate [1/s] at which two almost
identical starts drift apart. Positive means chaos; about zero means regular motion.
"""

import numpy as np

from pendulum import release, rk4_step, simulate


def peak_growth_rate(pendulum, angle_deg, offset_deg=1.0, duration=50.0, every=1.0):
    """The method from the original paper.

    Release two pendulums offset_deg apart, take ln(separation) once every
    `every` seconds and return its steepest slope.

    This finds the fastest burst of separation, not the long-run average. It is
    positive even for regular motion, so it cannot tell chaos from order.
    """
    dt = 0.01
    start = np.stack([release(angle_deg), release(np.asarray(angle_deg) + offset_deg)], 1)
    t, states = simulate(pendulum, start, duration, dt)
    gap = np.degrees(np.abs(states[:, 0, 0] - states[:, 0, 1]))
    skip = round(every / dt)
    log_gap = np.log(gap[::skip] / offset_deg)
    return np.gradient(log_gap, t[::skip], axis=0).max(axis=0)


def largest_exponent(pendulum, angle_deg, duration=500.0, dt=0.005, every=0.5,
                     gap=1e-8, settle=50.0):
    """Largest Lyapunov exponent by the Benettin method.

    Follow a pendulum and a neighbour a tiny distance `gap` away in all four
    state variables. Every `every` seconds, record how much the gap grew, then
    pull the neighbour back to the original distance. The gap never gets large,
    so the growth can be averaged for as long as needed.

    Growth in the first `settle` seconds is ignored while the neighbour turns
    towards the fastest-growing direction.
    """
    main = release(angle_deg)
    near = main + gap / 2.0  # equal offset in four variables: length = gap
    steps = round(every / dt)
    growth, counted = np.zeros(np.shape(main)[1:]), 0.0
    for i in range(round(duration / every)):
        for _ in range(steps):
            main = rk4_step(pendulum.derivative, main, dt)
            near = rk4_step(pendulum.derivative, near, dt)
        diff = near - main
        size = np.sqrt((diff**2).sum(axis=0))
        if i * every >= settle:
            growth += np.log(size / gap)
            counted += every
        near = main + diff * (gap / size)
    return growth / counted
