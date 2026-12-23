"""
A robot pilot that flies all four docking levels, without a window.
It proves that every level can be won, using only the keys that you have.

Run:  python robot_pilot.py
"""

import numpy as np

import mission as game

WAIT_AT = 8.0        # metres: where the robot stops to match the spin


def choose_keys(m):
    """Look at the shuttle, then decide which keys to hold down."""
    s = m.shuttle
    keys = set()
    ship_spin = game.rpm_to_rad(m.rpm)
    offset = np.hypot(*s.place)
    centred = offset < 0.25 and np.hypot(*s.slide) < 0.05

    # 1. Slide to the middle: fast when far away, slow when close
    wanted = -0.25 * s.place
    wanted *= min(1, 1.2 / max(np.hypot(*wanted), 0.001))
    change = wanted - s.slide
    c, sn = np.cos(s.roll), np.sin(s.roll)
    right = c * change[0] + sn * change[1]       # as seen from the shuttle
    up = -sn * change[0] + c * change[1]
    if offset < 0.25:
        keys.add("space")
    elif s.roll_speed < 0.5:
        if abs(right) > 0.06:
            keys.add("right" if right > 0 else "left")
        if abs(up) > 0.06:
            keys.add("up" if up > 0 else "down")

    # 2. Fly to the waiting point and stop. Once the spin matches, creep in
    matched = abs(s.roll_speed - ship_spin) < 0.12
    if matched:
        speed = 1.2
    else:
        # The fastest speed from which we can still brake in time
        speed = min(5, np.sqrt(2 * 1.2 * max(s.distance - WAIT_AT, 0)))
    if s.closing < speed - 0.05:
        keys.add("e")
    if s.closing > speed + 0.05:
        keys.add("d")

    # 3. Match the spin, but only when everything else is done
    ready = centred and s.distance < WAIT_AT + 1.5 and s.closing < 0.3
    if ready or s.roll_speed > 0.01:
        if s.roll_speed < ship_spin - 0.05:
            keys.add("s")
        if s.roll_speed > ship_spin + 0.05:
            keys.add("f")
    return keys


def fly(level):
    m = game.new_mission()
    m.level = level
    game.go_to_scene(m, 4)
    most_g, least_awake = 0, 1
    while m.state == "flying" and m.time < 120:
        m.held = choose_keys(m)
        game.step(m, 1 / 60)
        most_g = max(most_g, game.seat_g(m.shuttle))
        least_awake = min(least_awake, m.shuttle.awake)
    print(f"  {game.LEVELS[level]:4.1f} RPM   {m.message:10}  {m.time:3.0f} seconds   "
          f"up to {most_g:.1f} g   awake never below {100 * least_awake:.0f}%")
    return m.state == "docked"


def main():
    print("Gravity made by spinning, 28 m from the axis at 5.6 RPM:")
    print(f"  standing still          {game.g_force(5.6, 28):.2f} g")
    print(f"  walking with the spin   {game.g_force(5.6, 28, 1.4):.2f} g")
    print(f"  walking against it      {game.g_force(5.6, 28, -1.4):.2f} g")
    print("\nThe robot pilot:")
    results = [fly(level) for level in range(len(game.LEVELS))]
    print("\nAll levels can be won." if all(results) else "\nSOME LEVELS FAILED!")


if __name__ == "__main__":
    main()
