"""
Ray tracing a spinning (Kerr) black hole with a glowing disk.

Install:  pip install numpy numba matplotlib scipy
Run:      python kerr_black_hole.py

Real: light paths, lensing, frame dragging, Doppler and gravity colour shifts.
Made up: the star map, and the disk temperature (chosen to look good).

Units: G = c = M = 1, so a distance of 1 means "one black hole mass".
We follow light BACKWARDS: from the camera, out into space.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.ndimage import gaussian_filter

# ---------------- SETTINGS: play with these ----------------
SPIN = 0.95            # 0 = not spinning, must stay below 1
CAMERA_DISTANCE = 50.0
CAMERA_ANGLE = 82.0    # degrees. 90 = level with the disk, 5 = from above
FIELD_OF_VIEW = 44.0   # degrees, left to right
DISK_OUTER = 16.0
DISK_TEMPERATURE = 3800.0  # hottest part of the disk, in kelvin
WIDTH, HEIGHT = 1920, 1080
EXPOSURE = 15.0        # camera brightness
SMOOTHING = 2          # each pixel is an average of 2 x 2 rays
STEP = 0.01            # smaller = more accurate but slower
# -----------------------------------------------------------

# What can happen to a ray
FELL_IN = 0
HIT_DISK = 1
ESCAPED = 2


def horizon_radius(a):
    """Point of no return."""
    return 1 + np.sqrt(1 - a**2)


def disk_inner_radius(a):
    """Smallest stable circular orbit (ISCO). The disk stops here."""
    z1 = 1 + (1 - a**2)**(1/3) * ((1 + a)**(1/3) + (1 - a)**(1/3))
    z2 = np.sqrt(3 * a**2 + z1**2)
    return 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


# ---------------- PART 1: how light moves ----------------

# We track u = 1/r instead of r. Far away u is almost 0, close in it is big.
# With a = 0 the first function is the famous u'' + u = 3u^2 (times L^2).

@njit
def u_acceleration(u, a, L, Q):
    K = Q + (L - a)**2
    w = a**2 - a * L
    return 2 * w * u * (1 + w * u**2) - K * (u - 3 * u**2 + 2 * a**2 * u**3)


@njit
def theta_acceleration(theta, a, L):
    s = np.sin(theta)
    return np.cos(theta) * (L**2 / s**3 - a**2 * s)


@njit
def phi_speed(u, theta, a, L):
    top = 1 + (a**2 - a * L) * u**2
    bottom = 1 - 2 * u + a**2 * u**2
    return L / np.sin(theta)**2 - a + a * top / bottom


@njit
def trace_ray(r, theta, phi, v_r, v_theta, L, Q, a, disk_in, disk_out, step):
    """Follow one ray. Returns (what happened, r, theta, phi)."""
    horizon = 1 + np.sqrt(1 - a**2)
    u = 1 / r
    v_u = -v_r / r**2
    base_dt = step / np.sqrt(1 + L**2 + abs(Q))

    for i in range(20000):
        # Negative because we go back in time. Smaller steps near the poles,
        # where the phi direction spins around quickly.
        dt = -base_dt * min(1.0, 0.02 + 3 * abs(np.sin(theta)))

        old_u = u
        old_theta = theta
        old_phi_speed = phi_speed(u, theta, a, L)

        # Half a push, a full move, then the other half push (leapfrog)
        v_u += 0.5 * dt * u_acceleration(u, a, L, Q)
        v_theta += 0.5 * dt * theta_acceleration(theta, a, L)
        u += dt * v_u
        theta += dt * v_theta

        if u > 1 / (horizon * 1.005):
            return FELL_IN, 1 / u, theta, phi

        v_u += 0.5 * dt * u_acceleration(u, a, L, Q)
        v_theta += 0.5 * dt * theta_acceleration(theta, a, L)
        phi += 0.5 * dt * (old_phi_speed + phi_speed(u, theta, a, L))

        # Did we cross the flat plane where the disk lives?
        cos_before = np.cos(old_theta)
        cos_now = np.cos(theta)
        if (cos_before > 0) != (cos_now > 0):
            part = cos_before / (cos_before - cos_now)
            u_cross = old_u + part * (u - old_u)
            if u_cross > 0 and disk_in < 1 / u_cross < disk_out:
                return HIT_DISK, 1 / u_cross, theta, phi

        if u <= 0:      # 1/r = 0 means the ray reached infinity
            extra = u / v_u         # we went slightly too far: step back
            theta -= extra * v_theta
            phi -= extra * phi_speed(0.0, theta, a, L)
            return ESCAPED, 0.0, theta, phi

    return FELL_IN, 1 / u, theta, phi   # stuck circling: count as dark


@njit
def start_ray(x, y, r, theta, a):
    """
    Turn a pixel position (x right, y up) into a light ray at the camera.
    Returns v_r, v_theta, and the numbers that never change along the ray:
    L (spin around the axis) and Q (Carter constant), both per unit energy.
    """
    # Direction the light travels when it arrives at the camera
    length = np.sqrt(1 + x**2 + y**2)
    n_r = 1 / length
    n_theta = y / length
    n_phi = -x / length

    # Kerr metric at the camera
    s, c = np.sin(theta), np.cos(theta)
    sigma = r**2 + a**2 * c**2
    delta = r**2 - 2 * r + a**2
    A = (r**2 + a**2)**2 - delta * a**2 * s**2
    time_slowing = np.sqrt(sigma * delta / A)
    space_dragging = 2 * a * r / A
    ring_size = np.sqrt(A / sigma) * s

    energy = time_slowing + space_dragging * ring_size * n_phi
    L = ring_size * n_phi / energy
    v_r = np.sqrt(sigma * delta) * n_r / energy
    v_theta = np.sqrt(sigma) * n_theta / energy
    Q = v_theta**2 + c**2 * (L**2 / s**2 - a**2)
    return v_r, v_theta, L, Q, energy


# ---------------- PART 2: what colour we see ----------------

@njit
def disk_temperature(r, disk_in):
    """Simple thin-disk law, scaled so the hottest ring equals 1."""
    t = (r**-3 * (1 - np.sqrt(disk_in / r)))**0.25
    r_hot = disk_in * 49 / 36
    t_hot = (r_hot**-3 * (1 - np.sqrt(disk_in / r_hot)))**0.25
    return t / t_hot


@njit
def color_shift(r, a, L, energy):
    """
    Seen frequency / emitted frequency.
    Above 1: bluer and brighter. Below 1: redder and dimmer.
    Covers both the disk's motion (Doppler) and gravity.
    """
    orbit_speed = 1 / (r**1.5 + a)
    clock = (r**1.5 + a) / (r**0.75 * np.sqrt(r**1.5 - 3 * r**0.5 + 2 * a))
    return 1 / (energy * clock * (1 - orbit_speed * L))


@njit
def glow(wavelength_nm, temperature):
    """Planck's law: how bright a hot object is at one colour."""
    x = 1.4388e7 / (wavelength_nm * temperature)
    return (550 / wavelength_nm)**5 / (np.exp(x) - 1)


def make_sky():
    """A made-up sky: random stars plus a soft Milky Way band."""
    rng = np.random.default_rng(7)
    h, w = 1500, 3000
    stars = np.zeros((h, w, 3))
    for i in range(9000):
        row = int(np.arccos(rng.uniform(-1, 1)) / np.pi * h) % h
        col = rng.integers(w)
        tint = np.array([rng.uniform(0.7, 1), 0.85, rng.uniform(0.7, 1)])
        stars[row, col] += tint * min(rng.pareto(1.5) + 0.3, 12)
    stars = gaussian_filter(stars, (0.8, 0.8, 0), mode="wrap") * 0.15

    clouds = gaussian_filter(rng.normal(size=(h, w)), 25, mode="wrap")
    clouds = np.clip(1 + 0.4 * clouds / clouds.std(), 0, None)
    rows = np.linspace(0, np.pi, h)[:, None]
    cols = np.linspace(0, 2 * np.pi, w)[None, :]
    band_center = np.pi / 2 + 0.6 * np.sin(cols)
    band = 0.0008 * np.exp(-((rows - band_center) / 0.2)**2) * clouds
    return stars + band[:, :, None] * np.array([0.8, 0.8, 1.0])


@njit
def look_at_sky(sky, theta, phi):
    """Sky colour in one direction, blended from the 4 nearest sky pixels."""
    h, w = sky.shape[0], sky.shape[1]
    y = np.arccos(np.cos(theta)) / np.pi * h - 0.5
    x = (phi % (2 * np.pi)) / (2 * np.pi) * w - 0.5
    row, col = int(np.floor(y)), int(np.floor(x))
    fy, fx = y - row, x - col
    top, bottom = max(row, 0), min(row + 1, h - 1)
    left, right = col % w, (col + 1) % w
    return ((1 - fy) * ((1 - fx) * sky[top, left] + fx * sky[top, right])
            + fy * ((1 - fx) * sky[bottom, left] + fx * sky[bottom, right]))


# ---------------- PART 3: make the picture ----------------

@njit(parallel=True)
def render(width, height, a, cam_r, cam_theta, fov, disk_in, disk_out,
           disk_kelvin, sky, step):
    image = np.zeros((height, width, 3))
    zoom = np.tan(fov / 2)
    white = glow(550.0, disk_kelvin)

    for row in prange(height):          # rows run in parallel
        for col in range(width):
            x = (2 * (col + 0.5) / width - 1) * zoom
            y = (1 - 2 * (row + 0.5) / height) * zoom * height / width

            v_r, v_theta, L, Q, energy = start_ray(x, y, cam_r, cam_theta, a)
            result, r, theta, phi = trace_ray(
                cam_r, cam_theta, 0.0, v_r, v_theta, L, Q,
                a, disk_in, disk_out, step)

            if result == HIT_DISK:
                shift = color_shift(r, a, L, energy)
                T = shift * disk_kelvin * disk_temperature(r, disk_in)
                T = max(T, 300.0)
                image[row, col, 0] = glow(610.0, T) / white
                image[row, col, 1] = glow(550.0, T) / white
                image[row, col, 2] = glow(465.0, T) / white

            elif result == ESCAPED:
                image[row, col] = look_at_sky(sky, theta, phi)
            # FELL_IN stays black
    return image


# ---------------- PART 4: is the physics right? ----------------

def find_capture_edge(a, side):
    """Fire rays in the disk plane; find the L between 'in' and 'out'."""
    low, high = 0.0, 10.0
    r = 1000.0
    for i in range(40):
        middle = (low + high) / 2
        L = side * middle
        R = (r**2 + a**2 - a * L)**2 - (r**2 - 2 * r + a**2) * (L - a)**2
        # Rays run backwards, so an outgoing speed here travels inwards
        result, _, _, _ = trace_ray(r, np.pi / 2, 0.0, np.sqrt(R), 0.0,
                                    L, 0.0, a, 0.0, 0.0, STEP)
        if result == FELL_IN:
            low = middle
        else:
            high = middle
    return middle


def check_physics():
    print("Capture edge: this code vs exact formula")
    for a in [0.0, 0.5, 0.95]:
        exact_with = 6 * np.cos(np.arccos(-a) / 3) - a
        exact_against = 6 * np.cos(np.arccos(a) / 3) + a
        print(f"  spin {a:4.2f}  with spin: {find_capture_edge(a, 1):.4f}"
              f" vs {exact_with:.4f}   against spin: "
              f"{find_capture_edge(a, -1):.4f} vs {exact_against:.4f}")


def main():
    check_physics()
    print(f"Horizon at r = {horizon_radius(SPIN):.3f}, "
          f"disk starts at r = {disk_inner_radius(SPIN):.3f}")

    sky = make_sky()
    start = time.time()
    image = render(WIDTH * SMOOTHING, HEIGHT * SMOOTHING, SPIN,
                   CAMERA_DISTANCE, np.radians(CAMERA_ANGLE),
                   np.radians(FIELD_OF_VIEW), disk_inner_radius(SPIN),
                   DISK_OUTER, DISK_TEMPERATURE, sky, STEP)
    print(f"Rendered in {time.time() - start:.1f} seconds")

    # Average each block of rays into one pixel
    image = image.reshape(HEIGHT, SMOOTHING, WIDTH, SMOOTHING, 3).mean((1, 3))

    # Squash the huge brightness range so a screen can show it
    image = EXPOSURE * image
    image = image / (1 + image)
    image = image**(1 / 2.2)

    plt.imsave("kerr_black_hole.png", np.clip(image, 0, 1))
    print("Saved kerr_black_hole.png")


if __name__ == "__main__":
    main()
