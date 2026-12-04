"""HW5 "Roomba" brain, in plain Python (no ROS). roomba.py connects it to the robot.

Subsumption architecture: three behaviors in priority order. Every 0.05 s the highest one
that wants control decides the wheel command:
  1. stop         - lost: no tag reading for LOST_TIME seconds, so we don't know where we are
  2. stay inside  - the robot has crossed the virtual boundary: drive back inside
  3. cover        - drive back-and-forth lanes (lawnmower pattern) across the area

It also keeps a coverage grid: which 2 cm floor cells the robot's body has passed over.

Run on the laptop for the report figures (simulated run, or a real run's log):
  python3 coverage.py <out_dir> [run_dir]
"""

import math
import os
import sys

import numpy as np
import yaml

# Driving settings measured on this floor in HW3/HW4
DRIVE_SPEED = 0.75 * 1.22 / 5.8   # m/s at wheel command 0.15 (4 ft took 5.8 s at 0.20)
DRIVE_COMMAND = 0.15              # wheel command for DRIVE_SPEED
TURN_RATE = math.pi / 1.25        # rad/s turning LEFT in short bursts at TURN_STRENGTH (HW4 turn test)
TURN_STRENGTH = 0.45              # wheel command for turning left in place
# Right turns are much weaker at the same command: the right-turn test gave ~22 deg instead of 90
# at 0.45. At 0.6 the same bursts turned almost 90 deg, so right turns get their own numbers.
RIGHT_TURN_RATE = 0.9 * TURN_RATE  # rad/s turning RIGHT at RIGHT_TURN_STRENGTH
RIGHT_TURN_STRENGTH = 0.6
TURN_BURST = 0.2                  # longest single turn burst (s)
MIN_TURN = 0.1                    # shortest turn burst that actually moves the wheels (s)
DRIVE_BURST = 0.8                 # re-aim at the target this often while driving (s)
REST = 0.7                        # pause after each turn burst so the camera gets fresh frames (s)
TURN_IN_PLACE = math.radians(10)  # further off than this: stop and turn first
HEADING_GAIN = 1.0                # steering while driving
REACHED = 0.05                    # close enough to a lane end (m)
OUT_TOLERANCE = 0.10              # this far past the boundary triggers "stay inside" (m)
LOST_TIME = 20.0                  # no tag reading this long -> stop (s)
GRID = 0.02                       # coverage grid cell (m)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def load_map(path):
    with open(path) as f:
        return yaml.safe_load(f)


def lanes(m):
    """Lane end points for the lawnmower pattern: along x, stepping over in y."""
    lo, hi = m['boundary'], m['room'] - m['boundary']
    n = math.ceil((hi - lo) / m['lane_spacing'] - 1e-9) + 1   # lanes no further apart than spacing
    points = []
    for i in range(n):
        y = lo + i * (hi - lo) / (n - 1)
        points += [(lo, y), (hi, y)] if i % 2 == 0 else [(hi, y), (lo, y)]
    return points


class Roomba:
    def __init__(self, m):
        self.m = m
        self.route = lanes(m)
        self.lo, self.hi = m['boundary'], m['room'] - m['boundary']
        self.index = 0             # lane end we're heading to
        self.v, self.w = 0.0, 0.0
        self.burst_until = 0.0
        self.rest_until = 0.0
        self.turn_ended = 0.0      # when the last turn in place finished (older camera images are stale)
        self.back_inside = None    # target point while "stay inside" is in control
        self.behavior = 'cover'
        self.done = False
        self.reason = ''
        # coverage grid and the cells under the robot's body (a disc as wide as the robot)
        n = int(round(m['room'] / GRID))
        self.covered = np.zeros((n, n), dtype=bool)
        r = int(round(m['robot_width'] / 2 / GRID))
        self.footprint = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)
                          if i * i + j * j <= r * r]

    # ---------------- the behaviors (subsumption) ----------------

    def step(self, x, y, theta, now, last_fix):
        """Wheel command (v m/s, w rad/s) from the highest-priority behavior that wants control."""
        self.mark(x, y)
        for name, behavior in (('stop', lambda: self.stop(now, last_fix)),
                               ('stay inside', lambda: self.stay_inside(x, y, theta, now)),
                               ('cover', lambda: self.cover(x, y, theta, now))):
            command = behavior()
            if command is not None:
                self.behavior = name
                return command

    def stop(self, now, last_fix):
        if now - last_fix > LOST_TIME:
            self.done, self.reason = True, f'lost: no tag seen for {LOST_TIME:.0f} s'
            return self.set(0.0, 0.0)
        return None

    def stay_inside(self, x, y, theta, now):
        lo, hi = self.lo - OUT_TOLERANCE, self.hi + OUT_TOLERANCE
        if self.back_inside is None:
            if lo <= x <= hi and lo <= y <= hi:
                return None  # inside: nothing to do
            # aim for the nearest point 15 cm inside the boundary
            self.back_inside = (min(max(x, self.lo + 0.15), self.hi - 0.15),
                                min(max(y, self.lo + 0.15), self.hi - 0.15))
        tx, ty = self.back_inside
        if math.hypot(tx - x, ty - y) < REACHED:
            self.back_inside = None  # back inside: let "cover" take over again
            return None
        return self.go_to(tx, ty, x, y, theta, now)

    def cover(self, x, y, theta, now):
        tx, ty = self.route[self.index]
        distance = math.hypot(tx - x, ty - y)
        behind = abs(wrap(math.atan2(ty - y, tx - x) - theta)) > math.pi / 2
        if distance < REACHED or (distance < 0.15 and behind):  # reached (or just passed) it
            self.index += 1
            if self.index == len(self.route):
                self.done, self.reason = True, 'all lanes covered'
                return self.set(0.0, 0.0)
            tx, ty = self.route[self.index]
        return self.go_to(tx, ty, x, y, theta, now)

    # ---------------- shared driving (same as HW4's path follower) ----------------

    def go_to(self, tx, ty, x, y, theta, now):
        """Turn toward (tx, ty) in short bursts, then drive to it, steering as it goes."""
        if now < self.burst_until:
            return self.v, self.w                 # in the middle of a burst: keep going
        if self.v == 0.0 and self.w != 0.0:       # a turn burst just ended: pause for the camera
            self.turn_ended = now
            self.rest_until = now + REST
            return self.set(0.0, 0.0)
        if now < self.rest_until:
            return self.set(0.0, 0.0)
        distance = math.hypot(tx - x, ty - y)
        angle_error = wrap(math.atan2(ty - y, tx - x) - theta)
        if abs(angle_error) > TURN_IN_PLACE:
            if self.v != 0.0:                     # still rolling: stop before turning
                self.rest_until = now + REST
                return self.set(0.0, 0.0)
            rate = TURN_RATE if angle_error > 0 else RIGHT_TURN_RATE
            self.burst_until = now + max(MIN_TURN, min(TURN_BURST, abs(angle_error) / rate))
            return self.set(0.0, math.copysign(rate, angle_error))
        self.burst_until = now + max(0.1, min(DRIVE_BURST, distance / DRIVE_SPEED))
        return self.set(DRIVE_SPEED, HEADING_GAIN * angle_error)

    def set(self, v, w):
        self.v, self.w = v, w
        return v, w

    # ---------------- coverage ----------------

    def mark(self, x, y):
        ci, cj = int(x / GRID), int(y / GRID)
        n = self.covered.shape[0]
        for di, dj in self.footprint:
            i, j = ci + di, cj + dj
            if 0 <= i < n and 0 <= j < n:
                self.covered[i, j] = True

    def coverage(self):
        """Fraction of the reachable area covered: where the robot's body can go inside the boundary."""
        r = self.m['robot_width'] / 2
        a, b = int((self.lo - r) / GRID), int(math.ceil((self.hi + r) / GRID))
        return self.covered[a:b, a:b].mean()


def wheels(v, w):
    """Speed (m/s) and turn rate (rad/s) -> [left, right] wheel commands."""
    forward = v * DRIVE_COMMAND / DRIVE_SPEED
    if w >= 0:
        turn = w * TURN_STRENGTH / TURN_RATE
    else:
        turn = w * RIGHT_TURN_STRENGTH / RIGHT_TURN_RATE   # right turns need a stronger command
    return forward - turn, forward + turn


# ---------------- laptop simulation and report figures ----------------

def simulate(m, dt=0.05):
    """Ideal run (robot goes exactly where commanded): (times, xs, ys)."""
    robot = Roomba(m)
    x, y, theta = m['start']['x'], m['start']['y'], m['start']['theta']
    t, ts, xs, ys = 0.0, [], [], []
    while not robot.done and t < 3600:
        v, w = robot.step(x, y, theta, t, t)
        x += v * math.cos(theta) * dt
        y += v * math.sin(theta) * dt
        theta = wrap(theta + w * dt)
        ts.append(t), xs.append(x), ys.append(y)
        t += dt
    return ts, xs, ys


def draw(m, out_dir, run_dir=None):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if run_dir:
        with open(os.path.join(run_dir, 'trajectory.csv')) as f:
            rows = list(csv.DictReader(f))
        ts = [float(r['time']) for r in rows]
        xs = [float(r['x']) for r in rows]
        ys = [float(r['y']) for r in rows]
        label = 'driven (robot estimate)'
    else:
        ts, xs, ys = simulate(m)
        label = 'simulated'

    # replay the path through the coverage grid
    robot = Roomba(m)
    percent = []
    for x, y in zip(xs, ys):
        robot.mark(x, y)
        percent.append(100 * robot.coverage())

    room, lo, hi = m['room'], m['boundary'], m['room'] - m['boundary']
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    for ax in (ax1, ax2):
        ax.add_patch(Rectangle((0, 0), room, room, fill=False, color='black', lw=2))
        ax.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, ls='--', color='tab:red',
                               label='virtual boundary (1 ft in)'))
        for tag_id, t in m['tags'].items():
            ax.plot(t['x'], t['y'], 's', color='black', ms=6)
            ax.annotate(str(tag_id), (t['x'], t['y']), textcoords='offset points',
                        xytext=(5, 5), fontsize=9)
        ax.set_xlim(-0.1, room + 0.1)
        ax.set_ylim(-0.1, room + 0.1)
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
    lx, ly = zip(*lanes(m))
    ax1.plot(lx, ly, color='lightgray', lw=1, label='planned lanes')
    ax1.plot(xs, ys, color='tab:blue', lw=1.2, label=label)
    ax1.plot(m['start']['x'], m['start']['y'], 'g*', ms=14, label='start')
    ax1.set_title('Trajectory')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    ax2.imshow(robot.covered.T, origin='lower', extent=[0, room, 0, room], cmap='Greens',
               vmin=0, vmax=1.5)
    ax2.set_title(f'Floor covered by the robot: {percent[-1]:.0f}% of the reachable area')
    ax3.plot(ts, percent, color='tab:green')
    ax3.set_xlabel('time (s)')
    ax3.set_ylabel('area covered (%)')
    ax3.set_ylim(0, 100)
    ax3.grid(alpha=0.3)
    ax3.set_title('Coverage over time')
    name = 'coverage_run.png' if run_dir else 'coverage_simulated.png'
    fig.savefig(os.path.join(out_dir, name), dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'{label}: {ts[-1]:.0f} s, {percent[-1]:.1f}% covered, {len(lanes(m)) // 2} lanes '
          f'-> {os.path.join(out_dir, name)}')


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out_dir, exist_ok=True)
    draw(load_map(os.path.join(here, '..', 'config', 'hw5_map.yaml')), out_dir,
         sys.argv[2] if len(sys.argv) > 2 else None)
