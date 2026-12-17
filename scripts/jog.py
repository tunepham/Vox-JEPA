"""Keyboard jogging for the SO-101 follower: hold a key to move a joint, with ramped velocity."""

import curses
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from voxjepa.robot import JOINTS, Limits, calibration_path, clamp, load_limits

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_follower"

KEYS = {
    "q": ("shoulder_pan", 1),  "a": ("shoulder_pan", -1),
    "w": ("shoulder_lift", 1), "s": ("shoulder_lift", -1),
    "e": ("elbow_flex", 1),    "d": ("elbow_flex", -1),
    "r": ("wrist_flex", 1),    "f": ("wrist_flex", -1),
    "t": ("wrist_roll", 1),    "g": ("wrist_roll", -1),
    "y": ("gripper", 1),       "h": ("gripper", -1),
}

SPEED = 20.0   # deg/s (gripper: %/s); change live with [ and ]
ACCEL = 80.0   # deg/s^2 ramp up/down
HOLD = 0.15    # seconds a key press keeps its joint moving
FPS = 50

def main(stdscr, limits: Limits):
    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID,
                              max_relative_target=None)
    robot = SO101Follower(cfg)
    robot.connect()
    obs = robot.get_observation()
    pos = {j: clamp(limits, j, obs[f"{j}.pos"]) for j in JOINTS}
    vel = {j: 0.0 for j in JOINTS}
    direction = {j: 0 for j in JOINTS}
    deadline = {j: 0.0 for j in JOINTS}
    speed = SPEED
    bus_ms = 0.0
    stdscr.nodelay(True)
    prev = next_t = last_ui = time.perf_counter()
    running = True
    try:
        while running:
            now = time.perf_counter()
            while True:
                ch = stdscr.getch()
                if ch == -1:
                    break
                if ch >= 256:
                    continue
                c = chr(ch).lower()
                if c == "x":
                    running = False
                elif c == "[":
                    speed = max(5.0, speed - 5.0)
                elif c == "]":
                    speed = min(60.0, speed + 5.0)
                elif c in KEYS:
                    j, s = KEYS[c]
                    direction[j] = s
                    deadline[j] = now + HOLD

            dt = now - prev
            prev = now
            for j in JOINTS:
                target_v = direction[j] * speed if now < deadline[j] else 0.0
                max_dv = ACCEL * dt
                vel[j] += max(-max_dv, min(max_dv, target_v - vel[j]))
                new = pos[j] + vel[j] * dt
                lo, hi = limits[j]
                if new <= lo or new >= hi:
                    new = clamp(limits, j, new)
                    vel[j] = 0.0
                    deadline[j] = 0.0
                pos[j] = new

            t0 = time.perf_counter()
            robot.send_action({f"{j}.pos": pos[j] for j in JOINTS})
            bus_ms = (time.perf_counter() - t0) * 1000

            if now - last_ui > 0.1:
                last_ui = now
                stdscr.erase()
                stdscr.addstr(0, 0, "hold: q/a pan  w/s lift  e/d elbow  r/f wrist  t/g roll  y/h gripper")
                stdscr.addstr(1, 0, f"[ ] speed ({speed:.0f})   x quit   bus {bus_ms:.1f} ms")
                for i, j in enumerate(JOINTS):
                    lo, hi = limits[j]
                    stdscr.addstr(3 + i, 0, f"{j:14s} {pos[j]:8.1f}  v={vel[j]:6.1f}  [{lo:.0f}, {hi:.0f}]")
                stdscr.refresh()

            next_t += 1 / FPS
            wait = next_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                next_t = time.perf_counter()
    finally:
        robot.disconnect()


def run():
    # load before curses takes over the terminal, so errors stay readable
    limits = load_limits(calibration_path(ROBOT_ID))
    curses.wrapper(main, limits)


if __name__ == "__main__":
    run()
