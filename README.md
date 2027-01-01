# Double Pendulum Chaos

How chaotic is a double pendulum, and does it matter how high you let it go?

Hang one pendulum from another and its motion becomes very hard to predict. This project derives the motion, simulates it in Python and measures how fast two nearly identical starts drift apart.

![Two chaos measures against release angle](figures/sweep.png)

## Result

Released from rest with the lower rod hanging down, this pendulum shows no chaos up to a release angle of about 65°. Beyond that, chaos grows with the release angle. The numbers behind the plot are in [`figures/sweep.csv`](figures/sweep.csv).

This is for equal masses and equal rods, with no friction. Other values will move the threshold.

## Two ways to measure it

- **Peak growth rate** is the method from my original 2024 paper. It takes the fastest burst of separation between two pendulums released 1° apart. It is positive at every angle, even for regular motion, so it cannot tell order from chaos.
- **Largest Lyapunov exponent** is the standard measure, computed here with the Benettin method. It averages the growth over a long time while keeping the two pendulums very close. Zero means regular motion and positive means chaos.

The paper found only a weak link between release angle and chaos. The second method shows that the link is strong, and that the noise came from the first method.

## Run it

```
pip install -r requirements.txt
python sweep.py     # recreates the figure
pytest              # runs the checks
```

| File | What it does |
| --- | --- |
| `pendulum.py` | Equations of motion, energy and a Runge-Kutta solver |
| `lyapunov.py` | The two chaos measures |
| `sweep.py` | Compares them across release angles |
| `test_pendulum.py` | The checks below |

## How it is checked

- The equations match a symbolic derivation from the Lagrangian.
- Total energy stays constant during a simulation.
- Small swings match the exact solution.
- The paper's value for a 90° release (3.065 per second) is reproduced.
- The exponent is about zero for a small release and clearly positive for a large one.

## Credits

The paper's code was adapted from Luke Polson's double pendulum tutorial, with help from ChatGPT. This version was rewritten from scratch with Claude and contains none of that code. The averaging method comes from Benettin et al. (1980).

Released under the [MIT License](LICENSE).
