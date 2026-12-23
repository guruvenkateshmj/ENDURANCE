# Wayfarer: dock with a spinning ship at a black hole

A giant ship is spinning out of control in front of a black hole. Fly the shuttle,
match its spin and dock before the g-forces knock you out.

![Docking at 68 RPM in front of the black hole](images/docking.jpg)

The black hole is ray traced live, using the code from
[Black_hole](https://github.com/guruvenkateshmj/Black_hole). The spinning, drifting
and docking follow real physics. It runs at about 57 fps at 720p on a MacBook Pro M4
(it is limited to 60).

| 1. Arrival | 2. Spin up | 3. Accident |
|---|---|---|
| ![The ship glides past](images/arrival.jpg) | ![Spinning makes gravity](images/spin.jpg) | ![The ship spins at 68 RPM](images/accident.jpg) |

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/guruvenkateshmj/ENDURANCE.git
cd ENDURANCE
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python mission.py
```

## How to dock

Keys **1** to **4** jump to a scene. Scene 4 is the docking, with four levels:
5.6, 20, 40 and 68 RPM.

| Key | |
|---|---|
| Arrows | Slide the shuttle |
| Space | Stop sliding |
| **E** / **D** | Forward / backward |
| **S** / **F** | Roll left / right |
| Enter | Try again / next level |

1. Slide until the dot is in the green ring.
2. Fly forward, and brake about 10 m before the port.
3. Roll until your spin matches the ship's.
4. Creep in and touch the port below 1.5 m/s.

**Slide first, roll last.** The thrusters are bolted to the shuttle, so once you
spin, they spin with you.

## The physics

Spinning makes "gravity", because the floor keeps pushing you towards the centre:

$$g_\text{force} = \frac{\omega^2 r}{9.81}$$

| 28 m from the axis | Spin | Feels like |
|---|---|---|
| Standing still | 5.6 RPM | 0.98 g |
| Walking with the spin | 5.6 RPM | 1.16 g |
| Walking against it | 5.6 RPM | 0.82 g |
| After the accident | 68 RPM | 145 g |

About 12 times the spin gives 147 times the force, because the spin is squared.

- **Nothing slows you down in space.** Let go of the keys and you keep drifting.
- **Your seat is 1.5 m from the roll axis.** At 68 RPM that means 7.8 g, and you
  pass out after about 12 seconds.

## Can it be won?

Yes. `robot_pilot.py` flies every level with the same keys that you have:

| Level | Time | Most g | Lowest "awake" |
|---|---|---|---|
| 5.6 RPM | 23 s | 0.1 | 100% |
| 20 RPM | 26 s | 0.7 | 100% |
| 40 RPM | 29 s | 2.7 | 100% |
| 68 RPM | 34 s | 7.7 | 34% |

Can you beat it?

## What is real, and what isn't

**Real:** the g-forces, the drifting, the turning thrusters, and the light bending
around the black hole.

**Simplified:** when you pass out. It is a rule of thumb: above 4 g, the more g,
the faster.

**Made up:** the ship, and its size next to the black hole. A real one would be far
too small to see, and it would break apart at 68 RPM.

## Files

| File | |
|---|---|
| `mission.py` | The game: physics, ship, scenes and controls |
| `robot_pilot.py` | The robot that proves every level can be won |
| `black_hole_deep.py`, `kerr_black_hole.py` | The black hole, copied from [Black_hole](https://github.com/guruvenkateshmj/Black_hole) |

## Credits

Inspired by the docking scene in *Interstellar*. The *Wayfarer* is an original ship,
not the one from the film, and this project has no connection to the film.

Built with [Claude](https://claude.ai), which wrote most of the code.

MIT licence.
