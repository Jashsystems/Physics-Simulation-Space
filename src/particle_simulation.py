"""
2D Point-Particle Newtonian Simulation
=======================================

A first-principles simulation of a single point particle in a bounded 2D
world, built only with Python + NumPy + Matplotlib.

Physics model
-------------
The particle obeys Newton's second law:

    F_net = m * a      =>      a = F_net / m

Every timestep we:
    1. Compute F_net (gravity, if enabled; zero otherwise)
    2. Compute a = F_net / m
    3. Integrate a -> v -> x using Velocity Verlet
    4. Check for boundary collisions, resolve them with a
       coefficient-of-restitution model, and log each collision event
       (time, wall, impact speed before/after) for analysis only -
       this bookkeeping never feeds back into the physics.
    5. Check whether the particle has come to rest on the floor; if
       so, stop the simulation there instead of running for a fixed
       preallocated time.

Position is NEVER set directly except at (a) the very first initial
condition, and (b) when clamping the position exactly onto a wall
during a collision to prevent it from tunnelling past the boundary.
All other motion emerges purely from integrating acceleration and
velocity.

Why you were confused about "how much it bounces"
---------------------------------------------------
Horizontal and vertical motion are fully decoupled here: gravity only
acts on vy, and each wall only reverses the velocity component
perpendicular to it. So the vertical motion is exactly the textbook
"bouncing ball" problem, which has a closed-form (calculus) solution
for the total settling time and number of bounces. Section 5.5 below
computes that closed form directly from y0, vy0, g and e, and prints
it next to what the numerical simulator actually produced - if the
physics is right, they should match closely. That match (or mismatch)
is the real, physically-grounded explanation of "why it bounces this
much", not just a visual effect.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ============================================================
# 1. PHYSICAL CONSTANTS (SI units) - no magic numbers anywhere
# ============================================================

STANDARD_EARTH_GRAVITY = 9.80665       # m/s^2, standard Earth gravity (g)
                                        # (used only as the suggested default)

# --- Default values, used if the user just presses Enter at a prompt ---
DEFAULT_GRAVITY_ENABLED = True          # bool
DEFAULT_GRAVITY_MAGNITUDE = STANDARD_EARTH_GRAVITY  # m/s^2
DEFAULT_PARTICLE_MASS = 1.0             # kg
DEFAULT_WORLD_WIDTH = 10.0              # m
DEFAULT_WORLD_HEIGHT = 8.0              # m
DEFAULT_RESTITUTION = 0.85              # dimensionless, 0 <= e <= 1

DEFAULT_INITIAL_X_FRACTION = 0.10       # fraction of WORLD_WIDTH
DEFAULT_INITIAL_Y_FRACTION = 0.75       # fraction of WORLD_HEIGHT
DEFAULT_INITIAL_SPEED = 5.0             # m/s
DEFAULT_INITIAL_ANGLE_DEG = 36.869897645844      # degrees, atan2(3, 4)


def ask_yes_no(prompt, default):
    """Yes/no prompt; Enter keeps default; anything else re-asks."""
    default_label = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{default_label}]: ").strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("Please answer 'y' or 'n'.")


def ask_positive_float(prompt, default):
    """Strictly-positive float prompt (e.g. mass, world size)."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a numeric value.")
            continue
        if value <= 0.0:
            print("Value must be strictly positive.")
            continue
        return value


def ask_nonnegative_float(prompt, default):
    """Non-negative float prompt (e.g. gravity magnitude, speed)."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a numeric value.")
            continue
        if value < 0.0:
            print("Value must be zero or positive.")
            continue
        return value


def ask_float(prompt, default):
    """Any real-valued float prompt (e.g. launch angle)."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return float(raw)
        except ValueError:
            print("Please enter a numeric value.")


def ask_float_in_range(prompt, default, min_val, max_val):
    """Float prompt constrained to [min_val, max_val] inclusive."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a numeric value.")
            continue
        if value < min_val or value > max_val:
            print(f"Value must be between {min_val} and {max_val}.")
            continue
        return value


print("=== Simulation setup ===")
GRAVITY_ENABLED = ask_yes_no("Enable gravity?", DEFAULT_GRAVITY_ENABLED)
if GRAVITY_ENABLED:
    GRAVITATIONAL_ACCELERATION = ask_nonnegative_float(
        f"Gravity magnitude in m/s^2 (Earth standard = {STANDARD_EARTH_GRAVITY})",
        DEFAULT_GRAVITY_MAGNITUDE,
    )
else:
    GRAVITATIONAL_ACCELERATION = 0.0

PARTICLE_MASS = ask_positive_float("Particle mass in kg", DEFAULT_PARTICLE_MASS)

WORLD_WIDTH = ask_positive_float(
    "World width in metres (x-extent)", DEFAULT_WORLD_WIDTH
)                                       # m, extent in x: [0, WORLD_WIDTH]
WORLD_HEIGHT = ask_positive_float(
    "World height in metres (y-extent)", DEFAULT_WORLD_HEIGHT
)                                       # m, extent in y: [0, WORLD_HEIGHT]

print("\n--- Initial position (must lie inside the world) ---")
INITIAL_X = ask_float_in_range(
    f"Initial x position in metres (0 to {WORLD_WIDTH})",
    round(DEFAULT_INITIAL_X_FRACTION * WORLD_WIDTH, 4), 0.0, WORLD_WIDTH,
)
INITIAL_Y = ask_float_in_range(
    f"Initial y position in metres (0 to {WORLD_HEIGHT})",
    round(DEFAULT_INITIAL_Y_FRACTION * WORLD_HEIGHT, 4), 0.0, WORLD_HEIGHT,
)
INITIAL_POSITION = np.array([INITIAL_X, INITIAL_Y])   # m, [x0, y0]

print("\n--- Initial velocity (speed and launch angle) ---")
INITIAL_SPEED = ask_nonnegative_float("Initial speed |v0| in m/s", DEFAULT_INITIAL_SPEED)
INITIAL_ANGLE_DEG = ask_float(
    "Launch angle in degrees, counterclockwise from +x axis "
    "(0 = +x, 90 = straight up, negative = below horizontal)",
    DEFAULT_INITIAL_ANGLE_DEG,
)
_angle_rad = np.radians(INITIAL_ANGLE_DEG)
INITIAL_VELOCITY = np.array([
    INITIAL_SPEED * np.cos(_angle_rad),
    INITIAL_SPEED * np.sin(_angle_rad),
])                                                     # m/s [vx0, vy0]

print("\n--- Wall elasticity ---")
COEFFICIENT_OF_RESTITUTION = ask_float_in_range(
    "Coefficient of restitution e (0 = dead stop, 1 = perfectly elastic, "
    "each bounce keeps a fraction e of impact speed)",
    DEFAULT_RESTITUTION, 0.0, 1.0,
)

print(
    f"\n-> mass={PARTICLE_MASS} kg | gravity="
    f"{(str(GRAVITATIONAL_ACCELERATION)+' m/s^2') if GRAVITY_ENABLED else 'OFF'} | "
    f"world={WORLD_WIDTH}x{WORLD_HEIGHT} m | e={COEFFICIENT_OF_RESTITUTION} | "
    f"start=({INITIAL_POSITION[0]:.3f},{INITIAL_POSITION[1]:.3f}) m | "
    f"v0=({INITIAL_VELOCITY[0]:.3f},{INITIAL_VELOCITY[1]:.3f}) m/s\n"
)

# Numerical integration timestep.
# A FIXED dt is used (not adaptive) so that:
#   - the simulation is deterministic and reproducible;
#   - Velocity Verlet's local truncation error (O(dt^3) per step,
#     O(dt^2) globally) is constant and controllable - halving dt
#     quarters the global error;
#   - animation frame timing stays synced with physical time.
DT = 0.005                              # s, integration timestep

# Safety cap only (not the expected runtime): with gravity + e<1 the
# particle loses energy every bounce and settles well before this;
# rest-detection below (REST_* constants) stops the sim early. This
# cap only protects pathological cases (gravity OFF, or e >= 1) that
# would otherwise never settle.
MAX_SIMULATION_TIME = 60.0              # s, hard upper bound on physical time
MAX_NUM_STEPS = int(MAX_SIMULATION_TIME / DT)

BOUNDARY_EPSILON = 1e-9                 # m, tolerance for wall-penetration test

# "Come to rest" thresholds. Under gravity + e < 1 the bounce HEIGHT
# shrinks geometrically each cycle -> 0, so we threshold on the peak
# height of each full bounce arc (not instantaneous velocity, which
# chatters near the floor once the bounce period drops to a handful
# of discrete timesteps).
REST_BOUNCE_HEIGHT_THRESHOLD = 0.005     # m, "no longer visibly bouncing"
REST_HEIGHT_THRESHOLD = 1e-3             # m, "effectively touching the floor"
REST_SUSTAIN_TIME = 0.25                 # s, must hold this long to confirm rest
REST_SUSTAIN_STEPS = max(1, int(REST_SUSTAIN_TIME / DT))


# ============================================================
# 2. FORCE MODEL
# ============================================================

def compute_net_force(mass):
    """
    F = [0, -m*g] if gravity is on, else F = [0, 0]. Gravity is the
    only modelled force (Newton's law of weight, F_gravity = m*g,
    downward). With gravity off, Newton's First Law applies: the
    particle moves in a straight line at constant velocity until it
    hits a wall.
    """
    if GRAVITY_ENABLED:
        return np.array([0.0, -mass * GRAVITATIONAL_ACCELERATION])
    return np.array([0.0, 0.0])


def compute_acceleration(mass):
    """Newton's Second Law: a = F_net / m."""
    return compute_net_force(mass) / mass


# ============================================================
# 3. COLLISION MODEL (coefficient of restitution)
# ============================================================
#
# Walls are treated as infinitely massive, immovable surfaces. For a
# 1D collision against an immovable wall, the definition of the
# coefficient of restitution is:
#
#       e = -(v_after / v_before)      (component normal to the wall)
#   =>  v_after = -e * v_before
#
# Only the velocity component PERPENDICULAR to the wall is reversed
# and scaled by e; the tangential component is untouched (smooth,
# frictionless wall) - this is exactly why the particle can keep
# sliding horizontally forever even after it has settled vertically.
#
# Energy check: KE_after = e^2 * KE_before in the normal direction, so
# e < 1 dissipates energy (heat/sound at impact), matching a real
# inelastic bounce. Every collision is logged for analysis only.

def resolve_boundary_collisions(position, velocity):
    """
    Detects/resolves collisions with the 4 walls of [0,W]x[0,H].
    Position is clamped exactly onto the wall (numerical fix for
    slight over-shoot within one discrete timestep - not "hardcoding"
    the trajectory). Returns (new_position, new_velocity, events).
    """
    x, y = position
    vx, vy = velocity
    events = []

    if x < 0.0 - BOUNDARY_EPSILON:
        v_before = vx
        x = 0.0
        vx = -COEFFICIENT_OF_RESTITUTION * vx
        events.append({"wall": "left", "v_before": v_before, "v_after": vx})
    elif x > WORLD_WIDTH + BOUNDARY_EPSILON:
        v_before = vx
        x = WORLD_WIDTH
        vx = -COEFFICIENT_OF_RESTITUTION * vx
        events.append({"wall": "right", "v_before": v_before, "v_after": vx})

    if y < 0.0 - BOUNDARY_EPSILON:
        v_before = vy
        y = 0.0
        vy = -COEFFICIENT_OF_RESTITUTION * vy
        events.append({"wall": "bottom", "v_before": v_before, "v_after": vy})
    elif y > WORLD_HEIGHT + BOUNDARY_EPSILON:
        v_before = vy
        y = WORLD_HEIGHT
        vy = -COEFFICIENT_OF_RESTITUTION * vy
        events.append({"wall": "top", "v_before": v_before, "v_after": vy})

    return np.array([x, y]), np.array([vx, vy]), events


# ============================================================
# 4. VELOCITY VERLET INTEGRATOR
# ============================================================
#
# Why Velocity Verlet rather than Euler or RK4:
#   - symplectic: for a conservative force like constant gravity it
#     conserves energy far better over long runs than plain Euler,
#     which systematically drifts;
#   - time-reversible, matching real Newtonian mechanics;
#   - needs only one force evaluation per step (cheap), yet reaches
#     2nd-order global accuracy, better than Euler's 1st order and
#     simpler than RK4 - the standard choice in particle/orbital/
#     molecular-dynamics simulation.
#
#   x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2      (i)  position update
#   a(t+dt) = F(x(t+dt)) / m                       (ii) new acceleration
#   v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt       (iii) velocity update

class ParticleSimulation:
    """Pure physics engine - no plotting code. Holds and advances state."""

    def __init__(self, mass, initial_position, initial_velocity):
        self.mass = mass
        self.position = np.array(initial_position, dtype=float)
        self.velocity = np.array(initial_velocity, dtype=float)
        self.acceleration = compute_acceleration(self.mass)

        self.time_history = [0.0]
        self.position_history = [self.position.copy()]
        self.velocity_history = [self.velocity.copy()]
        self.current_time = 0.0

        # Every wall collision, logged for analysis only (bounce
        # table, decay chart) - never read back into the physics.
        self.collision_log = []

        self._current_bounce_peak_height = 0.0
        self._was_on_floor_last_step = False
        self._consecutive_rest_steps = 0

    def step(self, dt):
        """Advance exactly one fixed timestep via Velocity Verlet, then resolve collisions."""
        new_position = (
            self.position + self.velocity * dt + 0.5 * self.acceleration * dt**2
        )
        new_acceleration = compute_acceleration(self.mass)
        new_velocity = (
            self.velocity + 0.5 * (self.acceleration + new_acceleration) * dt
        )
        new_position, new_velocity, events = resolve_boundary_collisions(
            new_position, new_velocity
        )

        self.position = new_position
        self.velocity = new_velocity
        self.acceleration = compute_acceleration(self.mass)
        self.current_time += dt

        self.time_history.append(self.current_time)
        self.position_history.append(self.position.copy())
        self.velocity_history.append(self.velocity.copy())

        for ev in events:
            speed_before = abs(ev["v_before"])
            speed_after = abs(ev["v_after"])
            ke_before = 0.5 * self.mass * speed_before**2
            ke_after = 0.5 * self.mass * speed_after**2
            self.collision_log.append({
                "step_index": len(self.time_history) - 1,
                "time": self.current_time,
                "position": self.position.copy(),
                "wall": ev["wall"],
                "speed_before": speed_before,
                "speed_after": speed_after,
                "energy_lost": ke_before - ke_after,
                "measured_e": (speed_after / speed_before) if speed_before > 0 else 0.0,
            })

    def has_come_to_rest(self):
        """
        True once the bounce-arc peak height has stayed below
        REST_BOUNCE_HEIGHT_THRESHOLD for REST_SUSTAIN_TIME seconds.
        Without gravity, or with e >= 1, the particle need never come
        to rest, so this always returns False and MAX_SIMULATION_TIME
        is what ends the run.
        """
        if not GRAVITY_ENABLED or GRAVITATIONAL_ACCELERATION == 0.0:
            return False
        if COEFFICIENT_OF_RESTITUTION >= 1.0:
            return False

        height_above_floor = self.position[1]
        on_floor_now = height_above_floor < REST_HEIGHT_THRESHOLD

        self._current_bounce_peak_height = max(
            self._current_bounce_peak_height, height_above_floor
        )

        just_landed = on_floor_now and not self._was_on_floor_last_step
        if just_landed:
            if self._current_bounce_peak_height < REST_BOUNCE_HEIGHT_THRESHOLD:
                self._consecutive_rest_steps += 1
            else:
                self._consecutive_rest_steps = 0
            self._current_bounce_peak_height = 0.0
        elif on_floor_now:
            self._consecutive_rest_steps += 1

        self._was_on_floor_last_step = on_floor_now
        return self._consecutive_rest_steps >= REST_SUSTAIN_STEPS

    def run_until_rest_or_cap(self, max_steps, dt):
        """Steps until rest is detected or max_steps is hit (safety cap)."""
        settled = False
        for _ in range(max_steps):
            self.step(dt)
            if self.has_come_to_rest():
                settled = True
                break

        if settled:
            trim_to = max(1, len(self.time_history) - REST_SUSTAIN_STEPS)
            self.time_history = self.time_history[:trim_to]
            self.position_history = self.position_history[:trim_to]
            self.velocity_history = self.velocity_history[:trim_to]
            self.collision_log = [
                ev for ev in self.collision_log if ev["step_index"] < trim_to
            ]
            # Pin the final vertical state to exact equilibrium (weight
            # balanced by the floor's normal force). Horizontal
            # velocity is untouched - real and undamped here, since
            # walls are frictionless.
            self.position_history[-1] = np.array([self.position_history[-1][0], 0.0])
            self.velocity_history[-1] = np.array([self.velocity_history[-1][0], 0.0])

        return settled


# ============================================================
# 5. RUN THE PHYSICS (independent of rendering)
# ============================================================

sim = ParticleSimulation(
    mass=PARTICLE_MASS,
    initial_position=INITIAL_POSITION,
    initial_velocity=INITIAL_VELOCITY,
)
settled_on_its_own = sim.run_until_rest_or_cap(max_steps=MAX_NUM_STEPS, dt=DT)

positions = np.array(sim.position_history)   # (N,2) m
velocities = np.array(sim.velocity_history)  # (N,2) m/s
times = np.array(sim.time_history)           # (N,)  s
speeds = np.linalg.norm(velocities, axis=1)  # (N,)  m/s
TOTAL_SIMULATION_TIME = times[-1]

if settled_on_its_own:
    print(f"Particle came to rest on its own at t = {TOTAL_SIMULATION_TIME:.3f} s.")
else:
    print(
        f"Particle did not come to rest within the {MAX_SIMULATION_TIME:.1f} s "
        f"safety cap (gravity OFF, or e >= 1)."
    )

# ============================================================
# 5.5 ANALYTICAL VERIFICATION - the actual "mind-blowing" part
# ============================================================
# Vertical motion here is exactly the textbook "bouncing ball"
# problem (Zeno's paradox: infinitely many bounces in finite time).
# It has a closed form. We derive it directly from y0, vy0, g, e -
# with NO numerical integration at all - and compare it to what the
# Velocity Verlet simulation actually produced above. Horizontal wall
# hits don't affect this (x and y motion are fully decoupled), so the
# comparison is valid regardless of how the particle bounces sideways.
if GRAVITY_ENABLED and GRAVITATIONAL_ACCELERATION > 0 and COEFFICIENT_OF_RESTITUTION < 1.0:
    g = GRAVITATIONAL_ACCELERATION
    y0, vy0 = INITIAL_POSITION[1], INITIAL_VELOCITY[1]
    e = COEFFICIENT_OF_RESTITUTION

    apex_height = y0 + (vy0**2) / (2 * g) if vy0 > 0 else y0
    if apex_height > WORLD_HEIGHT + BOUNDARY_EPSILON:
        print(
            "\n(Skipping closed-form check: the first arc reaches the "
            "ceiling, so the simple floor-only bouncing-ball formula "
            "doesn't apply here.)"
        )
    else:
        # Time of first floor impact: solve y0 + vy0*t - 0.5*g*t^2 = 0
        # for its positive root.
        t1 = (vy0 + np.sqrt(vy0**2 + 2 * g * y0)) / g

        # Impact speed via energy conservation: 0.5*v^2 = 0.5*vy0^2 + g*y0
        v_impact1 = np.sqrt(vy0**2 + 2 * g * y0)

        # Every later bounce is a symmetric "up-then-down" arc of
        # duration 2*v/g, with rebound speed shrinking by e each time.
        # Summing that infinite geometric series gives the total time
        # to come to rest, in closed form:
        analytical_settling_time = t1 + (2 * v_impact1 * e) / (g * (1 - e))

        # Peak height after bounce n decays as e^(2n) * (peak after
        # bounce 1), since height ~ (speed)^2 and speed ~ e^n.
        first_bounce_peak = (e * v_impact1) ** 2 / (2 * g)
        if first_bounce_peak > 0:
            predicted_bounce_count = max(1, int(np.ceil(
                np.log(REST_BOUNCE_HEIGHT_THRESHOLD / first_bounce_peak) / np.log(e**2)
            )))
        else:
            predicted_bounce_count = 0

        simulated_bounce_count = len(sim.collision_log)

        print("\n=== Closed-form solution vs numerical simulation (vertical motion) ===")
        print(f"{'':28s}{'closed-form':>14s}{'simulated':>14s}")
        print(f"{'settling time (s)':28s}{analytical_settling_time:>14.4f}{TOTAL_SIMULATION_TIME:>14.4f}")
        print(f"{'total wall collisions':28s}{'~' + str(predicted_bounce_count):>14s}{simulated_bounce_count:>14d}")
        print(
            "(closed-form bounce count only counts FLOOR bounces; the "
            "simulated total also includes any left/right/ceiling hits)"
        )

# --- Bounce-by-bounce console report (verifies KE_after = e^2 * KE_before) ---
if sim.collision_log:
    print(f"\n{len(sim.collision_log)} wall collisions:")
    print(f"{'#':>4} {'t (s)':>8} {'wall':>7} {'v_in':>8} {'v_out':>8} {'measured e':>11}")
    for idx, ev in enumerate(sim.collision_log[:15], start=1):
        print(
            f"{idx:>4} {ev['time']:>8.3f} {ev['wall']:>7} "
            f"{ev['speed_before']:>8.4f} {ev['speed_after']:>8.4f} {ev['measured_e']:>11.4f}"
        )
    if len(sim.collision_log) > 15:
        print(f"  ... ({len(sim.collision_log) - 15} more)")
    print(f"Configured e = {COEFFICIENT_OF_RESTITUTION:.4f} (measured e above should match)")
else:
    print("\nNo wall collisions occurred during this run.")


# ============================================================
# 6. RENDERING (Matplotlib) - purely visual, no physics here
# ============================================================
# Deliberately plain: default Matplotlib styling, a simple trajectory
# line, and a simple particle marker. Nothing here can affect the
# trajectory - it only reads the arrays computed in Section 5.

kinetic_energy = 0.5 * PARTICLE_MASS * speeds**2
potential_energy = (
    PARTICLE_MASS * GRAVITATIONAL_ACCELERATION * positions[:, 1]
    if GRAVITY_ENABLED else np.zeros_like(kinetic_energy)
)
total_energy = kinetic_energy + potential_energy

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
ax_world, ax_energy, ax_bounces = axes

# --- World view ---
ax_world.set_xlim(0, WORLD_WIDTH)
ax_world.set_ylim(0, WORLD_HEIGHT)
ax_world.set_aspect("equal")
ax_world.set_xlabel("x position (m)")
ax_world.set_ylabel("y position (m)")
ax_world.set_title("Trajectory")
ax_world.grid(alpha=0.3)

ax_world.plot(
    [0, WORLD_WIDTH, WORLD_WIDTH, 0, 0],
    [0, 0, WORLD_HEIGHT, WORLD_HEIGHT, 0],
    color="black", linewidth=1.5,
)

trail_line, = ax_world.plot([], [], color="tab:blue", linewidth=1, alpha=0.7)
particle_dot, = ax_world.plot([], [], "o", color="tab:red", markersize=8)
info_text = ax_world.text(
    0.02, 0.98, "", transform=ax_world.transAxes, va="top", ha="left", fontsize=9,
)

# --- Energy panel ---
ax_energy.set_xlabel("time (s)")
ax_energy.set_ylabel("energy (J)")
ax_energy.set_title("Energy vs Time")
ax_energy.grid(alpha=0.3)
ke_line, = ax_energy.plot([], [], label="Kinetic", color="tab:orange")
pe_line, = ax_energy.plot([], [], label="Potential", color="tab:green")
te_line, = ax_energy.plot([], [], label="Total", color="tab:purple")
ax_energy.set_xlim(0, TOTAL_SIMULATION_TIME)
ax_energy.set_ylim(
    min(total_energy.min(), potential_energy.min(), 0) * 1.1 - 1,
    max(kinetic_energy.max(), total_energy.max()) * 1.1 + 1,
)
ax_energy.legend(loc="upper right", fontsize=8)

# --- Bounce decay panel: simulated peak heights vs closed-form e^(2n) prediction ---
ax_bounces.set_xlabel("bounce number (floor bounces only)")
ax_bounces.set_ylabel("peak height (m, log scale)")
ax_bounces.set_title("Bounce Height Decay")
ax_bounces.grid(alpha=0.3)

bottom_events = [ev for ev in sim.collision_log if ev["wall"] == "bottom"]
if bottom_events and GRAVITY_ENABLED and GRAVITATIONAL_ACCELERATION > 0:
    bottom_steps = [0] + [ev["step_index"] for ev in bottom_events] + [len(positions) - 1]
    simulated_peaks = [
        positions[bottom_steps[i]:bottom_steps[i + 1] + 1, 1].max()
        for i in range(len(bottom_steps) - 1)
    ]
    # simulated_peaks[0] = apex before the first bounce (not a "bounce
    # peak" in the e^2 sense); simulated_peaks[1:] follow the decay law.
    post_bounce_peaks = np.array(simulated_peaks[1:])
    post_bounce_peaks = post_bounce_peaks[post_bounce_peaks > 0]
    if len(post_bounce_peaks) > 0:
        n = np.arange(1, len(post_bounce_peaks) + 1)
        theory = post_bounce_peaks[0] * (COEFFICIENT_OF_RESTITUTION ** (2 * (n - 1)))
        ax_bounces.plot(n, post_bounce_peaks, "o", color="tab:red", label="simulated", markersize=5)
        ax_bounces.plot(n, theory, "--", color="black", linewidth=1, label="theory: $e^{2n}$")
        ax_bounces.set_yscale("log")
        ax_bounces.legend(loc="upper right", fontsize=8)
    else:
        ax_bounces.text(0.5, 0.5, "not enough bounces", transform=ax_bounces.transAxes,
                         ha="center", va="center")
else:
    ax_bounces.text(0.5, 0.5, "no floor bounces occurred", transform=ax_bounces.transAxes,
                     ha="center", va="center")

# Adaptive frame stride: keep total animation frames reasonable
# regardless of how many physics steps were simulated.
TARGET_FRAME_COUNT = 400
FRAME_STRIDE = max(1, len(times) // TARGET_FRAME_COUNT)
frame_indices = list(range(0, len(times), FRAME_STRIDE))
if frame_indices[-1] != len(times) - 1:
    frame_indices.append(len(times) - 1)

collision_step_indices = np.array([ev["step_index"] for ev in sim.collision_log], dtype=int)


def init_animation():
    trail_line.set_data([], [])
    particle_dot.set_data([], [])
    info_text.set_text("")
    ke_line.set_data([], [])
    pe_line.set_data([], [])
    te_line.set_data([], [])
    return trail_line, particle_dot, info_text, ke_line, pe_line, te_line


def update_animation(frame_number):
    i = frame_indices[frame_number] if frame_number < len(frame_indices) else len(times) - 1
    i = min(i, len(times) - 1)

    trail_line.set_data(positions[:i + 1, 0], positions[:i + 1, 1])
    particle_dot.set_data([positions[i, 0]], [positions[i, 1]])

    bounce_count_so_far = int(np.sum(collision_step_indices <= i)) if len(collision_step_indices) else 0
    info_text.set_text(
        f"t = {times[i]:.2f} s\n|v| = {speeds[i]:.2f} m/s\n"
        f"e = {COEFFICIENT_OF_RESTITUTION}\nbounces = {bounce_count_so_far}"
    )

    ke_line.set_data(times[:i + 1], kinetic_energy[:i + 1])
    pe_line.set_data(times[:i + 1], potential_energy[:i + 1])
    te_line.set_data(times[:i + 1], total_energy[:i + 1])

    return trail_line, particle_dot, info_text, ke_line, pe_line, te_line


anim = animation.FuncAnimation(
    fig, update_animation, frames=len(frame_indices), init_func=init_animation,
    interval=DT * FRAME_STRIDE * 1000, blit=True, repeat=False,
)

plt.tight_layout()
plt.show()
