## v1 — 2D Bouncing Point Particle

**What it is:** A single point mass in a bounded, frictionless 2D world,
falling under a constant gravitational field and bouncing inelastically off
the four walls. Motion is produced entirely by integrating Newton's second
law — no bounce count, bounce height, or settling time is ever hardcoded.

**Method:** Velocity Verlet integration (2nd-order, symplectic, exact for
constant-acceleration free flight) + a coefficient-of-restitution collision
model (`v_after = -e * v_before` on the wall-normal velocity component only).

**Validated against:** the closed-form analytical solution to the classic
bouncing-ball problem, derived independently from initial conditions with no
numerical integration. Under the default configuration (m=1kg, g=9.80665 m/s²,
e=0.85, launched from (1,6)m at (4,3) m/s):

| Quantity | Closed-form | Simulated |
|---|---|---|
| First impact time | 1.4536 s | 1.455 s |
| Settling time | 14.4610 s | 15.0800 s |
| Restitution (every bounce) | 0.8500 | 0.8500 |

Full derivation, code walkthrough, plots, and an honest list of known
limitations (including a confirmed off-by-one in a console-only bounce-count
formula, and the discrete collision-timing approximation that accounts for
most of the ~4% settling-time gap).

**Next:** v2 swaps the uniform-gravity force law for Newton's law of universal
gravitation to build an orbital solar-system simulation, validated against
Kepler's laws.
