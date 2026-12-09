# Space Simulator — v1: 2D Newtonian Particle Engine

A physics simulator built from first principles with **Python, NumPy and Matplotlib**. No physics libraries, no game engines.

**v1 is the foundation.** It simulates a single point particle bouncing around a bounded 2D box under uniform gravity. The long-term goal is a full space simulator: planets, stars, orbits, black holes and more. See the [Roadmap](#roadmap).

---

## What v1 does

- Simulates a point particle obeying **Newton's second law** (`a = F / m`)
- Integrates motion with the **Velocity Verlet** method (symplectic, time-reversible, one force evaluation per step)
- Handles wall collisions using a **coefficient of restitution** (`e`) model
- Logs every collision (time, wall, impact speed before/after, energy lost, measured `e`)
- Detects when the particle has **come to rest** and stops automatically instead of running for a fixed time
- Compares the numerical result against a **closed-form analytical solution** for the bouncing ball
- Shows a live animation with three panels:
  1. **Trajectory** of the particle in the world
  2. **Energy vs time** (kinetic, potential, total)
  3. **Bounce height decay** (simulated vs theoretical `e^(2n)`)

---

## Requirements

- Python 3.8+
- NumPy
- Matplotlib

```bash
pip install numpy matplotlib
```

## Run

```bash
python particle_simulation.py
```

The script asks for its parameters in the terminal. **Press Enter at any prompt to accept the default.**

| Parameter | Default | Notes |
|---|---|---|
| Enable gravity | Yes | With gravity off, the particle moves in a straight line until it hits a wall |
| Gravity magnitude | 9.80665 m/s² | Try 1.62 (Moon) or 24.79 (Jupiter) |
| Particle mass | 1.0 kg | Must be > 0 |
| World width / height | 10 m / 8 m | Box spans `[0, W] × [0, H]` |
| Initial x / y position | 1.0 m / 6.0 m | Must be inside the world |
| Initial speed | 5.0 m/s | Must be ≥ 0 |
| Launch angle | 36.87° | Counterclockwise from +x axis |
| Coefficient of restitution | 0.85 | 0 = dead stop, 1 = perfectly elastic |

---

## How it works

### 1. Force model
Gravity is the only force: `F = [0, -m·g]`. Acceleration is `a = F / m`.

### 2. Integration: Velocity Verlet
```
x(t+dt) = x(t) + v(t)·dt + ½·a(t)·dt²
a(t+dt) = F(x(t+dt)) / m
v(t+dt) = v(t) + ½·(a(t) + a(t+dt))·dt
```
A **fixed timestep** (`DT = 0.005 s`) keeps runs deterministic and reproducible.

### 3. Collisions
Walls are immovable and frictionless. On impact, only the velocity component *perpendicular* to the wall is flipped and scaled:

```
v_after = -e · v_before
```

So kinetic energy in that direction drops by a factor of `e²`. The tangential component is untouched.

### 4. Rest detection
With gravity on and `e < 1`, bounce height shrinks geometrically. The sim stops once the peak height of each bounce stays below 5 mm for 0.25 s. If the particle can never settle (gravity off, or `e ≥ 1`), a 60 s safety cap ends the run.

### 5. Analytical verification
Vertical motion is the classic bouncing-ball problem, which has a closed-form solution. The script computes the total settling time directly:

```
t_total = t₁ + (2 · v_impact · e) / (g · (1 − e))
```

and prints it next to what the simulation produced. If the integrator and collision model are correct, the two should closely agree. (This check is skipped if the first arc hits the ceiling.)

---

## Project structure

`particle_simulation.py` is a single file, organised in sections:

| Section | Contents |
|---|---|
| 1 | Constants, defaults, and terminal input helpers |
| 2 | Force model (`compute_net_force`, `compute_acceleration`) |
| 3 | Collision model (`resolve_boundary_collisions`) |
| 4 | `ParticleSimulation` class: Velocity Verlet stepping, rest detection |
| 5 / 5.5 | Run the physics, then compare with the closed-form solution |
| 6 | Matplotlib rendering and animation (visual only, never affects physics) |

Physics and rendering are deliberately separate: the plots only read the arrays the engine produced.

---

## Known limitations (v1)

- One particle only, with no particle–particle interaction
- Gravity is uniform and constant (`g` pointing down), not position-dependent
- No drag or friction
- Parameters are collected with `input()` at import time and stored as module-level globals, so the code is not yet reusable as a library
- No automated tests
- 2D only

---

## Roadmap

Planned direction toward a general space simulator. These are goals, not yet implemented:

- [ ] **Newtonian gravity between bodies** (`F = G·m₁·m₂ / r²`) replacing uniform gravity
- [ ] **N-body engine**: multiple bodies with positions, velocities and masses in a clean `Body` class
- [ ] **Planets and orbits**: circular and elliptical orbits, escape velocity, energy and angular-momentum conservation checks
- [ ] **Space-scale units**: AU, solar masses, and proper unit scaling
- [ ] **Better integrators and adaptive timestep** for close encounters
- [ ] **Black holes**: event horizon (Schwarzschild radius `2GM/c²`), capture of anything that crosses it, accretion-style behaviour
- [ ] **Moons, stars, asteroids, binary systems**
- [ ] **Configuration files** instead of terminal prompts
- [ ] **3D** simulation and rendering
- [ ] **Performance**: vectorised force computation, then Barnes–Hut for many bodies
- [ ] **Tests** against known analytical results (Kepler orbits, two-body problem)

---

## Why build it this way?

The aim is to understand the physics rather than hide it. Every number comes from an equation, every result can be checked against theory, and position is never set by hand except for the initial condition and the clamp onto a wall during a collision.

---

## License

Add a license of your choice (e.g. MIT) here.
