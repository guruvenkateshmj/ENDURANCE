"""
A deeper black hole: a movie look, a spaceship, cloudy glowing gas, bent
grids, and falling in.

Run:  python black_hole_deep.py
Keep this file in the same folder as kerr_black_hole.py.

  LOOK      M  switch between MOVIE and REAL
            C  fly along with the ship      E  explorer ship on / off
  MOVE      drag  move around the hole      scroll      closer / further
            shift + drag  look around       up / down   change the spin
            V  look behind you              O  wide lens
            F  FALL IN (press again to climb back out)
  SEE       G  grid bent by gravity         L  lines on the sky
            T  planet (movie) / star (real)     D  disk     P  clouds
  CAMERA    left / right  darker / brighter     1 2 3  540p / 720p / 1080p
            SPACE  pause (the picture sharpens)
            S  save picture     R  reset      ESC  quit

HOW IT WORKS: three programs run on the graphics chip, one after another.
  TRACE  follows one light ray per pixel, backwards from the camera. Inside
         the gas it collects light bit by bit, like looking through fog.
  PAINT  adds the stars, the Milky Way and the grids behind the gas.
  SHOW   adds camera glow and squeezes the brightness onto your screen.

REAL: light paths, Doppler and gravity colour shifts, light delay, the gas
speeds (also the part falling in), how gas hides light, the falling camera.
MADE UP: cloud shapes, disk temperature and thickness, the sky, and the
size of the ship (a real one would be far too small to see).

MOVIE mode bends the truth on purpose: no colour shifts, so both sides of the
disk look the same, and almost one temperature everywhere. The bent light is still real.

Units: G = c = M = 1, like in kerr_black_hole.py.
"""

import time
from types import SimpleNamespace

import glfw
import matplotlib.pyplot as plt
import moderngl
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from kerr_black_hole import disk_inner_radius, horizon_radius

# ---------------- SETTINGS: play with these ----------------
MOVING_SIZES = [(960, 540), (1280, 720), (1920, 1080)]   # keys 1, 2, 3
MOVING_STEP = 0.03          # bigger = faster but less accurate
STILL_SIZE = (2880, 1620)   # used when paused
STILL_STEP = 0.01
STRIPS = 48                 # the sharp picture is made in this many pieces

DISK_OUTER = 18.0
DISK_THICKNESS = 0.055      # half thickness, compared to the distance r
DISK_OPACITY = 1.6          # low = see-through mist, high = solid
DISK_TEMPERATURE = 5600.0   # hottest part of the disk, in kelvin
CLOUDS = 1.15               # 0 = smooth, 2 = very patchy

# The movie look
MOVIE_TEMPERATURE = 4300.0  # almost the same everywhere
MOVIE_THICKNESS = 0.018
MOVIE_DISK_START = 6.5      # leaves a dark gap around the hole
MOVIE_EXPOSURE = 0.13       # compared to the real look
MOVIE_GLOW = 0.24
MOVIE_LENS = 60.0           # wide enough to show the bent sky around the hole
MOVIE_SKY = 5.0             # makes up for the darker film exposure
MOVIE_SHAPE = 2.39          # picture width / height, like in the cinema
FILM_GRAIN = 0.022

SHIP_DISTANCE = 30.0
SHIP_SIZE = 0.9
PLANET_SIZE = 0.8

STAR_DISTANCE = 24.0        # keep it bigger than DISK_OUTER + STAR_SIZE
STAR_SIZE = 2.0
STAR_TEMPERATURE = 9000.0
STAR_BRIGHTNESS = 1.5

CAMERA_GLOW = 0.10          # 0 = off
STAR_DOT = 0.040            # size of a star in degrees (real ones are far smaller)
LENS = 44.0                 # field of view in degrees
WIDE_LENS = 95.0
TIME_SPEED = 12.0           # black hole time units per second
MAX_FPS = 60
# -----------------------------------------------------------


# ---------------- THE GRAPHICS PROGRAMS (GLSL) ----------------

COVER_EVERYTHING = """
#version 330 core
void main() {
    vec2 corner = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                       (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
"""

# Small pieces that both TRACE and PAINT use
SHARED = """
#version 330 core
const float PI = 3.14159265;

// Planck's law: the red, green and blue light of something this hot
vec3 glow(float kelvin) {
    vec3 wavelength = vec3(610.0, 550.0, 465.0);
    return pow(550.0 / wavelength, vec3(5.0))
           / (exp(1.4388e7 / (wavelength * max(kelvin, 300.0))) - 1.0);
}
"""

TRACE = SHARED + f"const float MOVIE_KELVIN = {MOVIE_TEMPERATURE:.1f};" + """
uniform vec2 size;          // picture size in pixels
uniform float zoom;
uniform vec2 look;          // looking sideways and up, in radians
uniform float roll;         // tilting your head, in radians
uniform float a;            // spin
uniform float cam_r;
uniform float cam_theta;
uniform float cam_phi;
uniform float fall_speed;   // camera speed towards the hole, 1 = light speed
uniform float now;
uniform float u_max;        // 1 / horizon radius (just outside it)
uniform float step_size;
uniform int max_steps;
uniform float grain;        // changes every frame, so the grain averages out

uniform int grid_on;
uniform int disk_on;
uniform float disk_in;      // last stable orbit: inside it, gas falls
uniform float disk_out;
uniform float thickness;
uniform float opacity;
uniform float disk_kelvin;
uniform float cloudiness;
uniform vec3 cloud_shape;   // repeats around, detail outwards, spiral
uniform int movie;          // 1 = movie look
uniform float disk_start;   // movie: where the disk begins
uniform float gas_energy;   // energy and spin of gas on the last stable orbit
uniform float gas_L;
uniform sampler3D noise;

uniform float star_r;
uniform float star_size;    // 0 = no star
uniform float star_phi;
uniform float star_kelvin;
uniform float star_brightness;

uniform float ship_r;
uniform float ship_size;    // 0 = no ship
uniform float ship_phi;
uniform float ship_roll;
uniform float lamp;         // how strongly the disk lights up ship and planet
uniform float blink;

layout(location = 0) out vec4 out_light;  // collected light, and how much
                                          // of the background shines through
layout(location = 1) out vec4 out_sky;    // direction in the sky, colour shift
                                          // (all 0 if the ray fell in)
layout(location = 2) out vec4 out_grid;   // first 2 crossings of the disk plane

const float NOWHERE = 1.0e6;

// ---- How light moves: the same as in black_hole_live.py ----

float push_on_u(float u, float K, float w) {
    return 2.0 * w * u * (1.0 + w * u * u)
           - K * (u - 3.0 * u * u + 2.0 * a * a * u * u * u);
}

vec3 push_on_n(vec3 n, float S) {
    float z = n.z;
    return -(S + 2.0 * a * a * z * z) * n + vec3(0.0, 0.0, a * a * z);
}

float drag_speed(float u, float w) {
    return -a + a * (1.0 + w * u * u) / (1.0 - 2.0 * u + a * a * u * u);
}

float time_speed(float u, float w, float z, float L) {
    float au2 = a * a * u * u;
    return (1.0 + au2) * (1.0 + w * u * u) / (u * u * (1.0 - 2.0 * u + au2))
           + a * L - a * a * (1.0 - z * z);
}

// ---- The gas ----

// How fast gas falls once it is inside the last stable orbit (exact)
float infall_speed(float r) {
    if (r >= disk_in) return 0.0;
    return sqrt(2.0 / (3.0 * disk_in)) * pow(disk_in / r - 1.0, 1.5);
}

// The light's energy as measured by someone riding along with the gas.
// v_r is how fast the light moves outwards.
float energy_in_gas(float r, float L, float v_r) {
    if (r >= disk_in) {                         // circular orbit
        float r15 = r * sqrt(r);
        float clock = (r15 + a)
                      / (pow(r, 0.75) * sqrt(r15 - 3.0 * sqrt(r) + 2.0 * a));
        return clock * (1.0 - L / (r15 + a));
    }
    float delta = r * r - 2.0 * r + a * a;      // falling in
    float gas_t = ((r * r + a * a + 2.0 * a * a / r) * gas_energy
                   - 2.0 * a * gas_L / r) / delta;
    float gas_phi = (2.0 * a * gas_energy / r + (1.0 - 2.0 / r) * gas_L) / delta;
    return gas_t - L * gas_phi + v_r * infall_speed(r) / delta;
}

float random(float i) {
    return fract(sin(i * 12.9898) * 43758.5453);
}

// Clouds are cut into thin rings, and each ring turns at its own correct
// speed. "height" is measured in disk thicknesses.
float one_ring(float ring, float log_r, float phi, float height, float t) {
    float r = max(exp(ring * 0.16), disk_in);
    float turned = phi - t / (r * sqrt(r) + a) + 2.0 * PI * random(ring);
    vec3 where = vec3((turned + cloud_shape.z * log_r) / (2.0 * PI) * cloud_shape.x,
                      cloud_shape.y * log_r, 0.10 * height);
    return textureLod(noise, where, 0.0).r
           + 0.55 * textureLod(noise, where * vec3(3.0, 3.0, 2.0), 0.0).r;
}

float clouds(float r, float phi, float height, float t) {
    float log_r = log(r);
    if (r < disk_in) phi -= 4.0 * (disk_in / r - 1.0);   // falling: long streams
    float x = log_r / 0.16;
    float ring = floor(x);
    float blend = smoothstep(0.0, 1.0, x - ring);
    float mixed = mix(one_ring(ring, log_r, phi, height, t),
                      one_ring(ring + 1.0, log_r, phi, height, t), blend);
    // Averaging two patterns makes them paler, so bring the contrast back
    return mixed / sqrt(blend * blend + (1.0 - blend) * (1.0 - blend));
}

// Collect the light from one step through the gas
void through_gas(float r, float z0, float z1, float phi, float t, float dt, float where,
                 float v_r, float L, float energy,
                 inout vec3 light, inout float clear) {
    float H = thickness * r;
    // Gas is densest in the middle plane. tanh adds it up exactly from z0 to z1
    float dz = z1 - z0;
    float middle = mix(z0, z1, where) / H;
    float layer = abs(dz) > 0.02 * H
                  ? H * (tanh(z1 / H) - tanh(z0 / H)) / dz
                  : 1.0 / (cosh(middle) * cosh(middle));
    if (layer < 0.002) return;

    float density = opacity / (2.0 * H);
    density *= 1.0 - smoothstep(0.55, 1.0, r / disk_out);
    float x = sqrt(disk_in / max(r, disk_in));
    float heat = pow(pow(x, 6.0) * (1.0 - 0.9 * x) / 0.1064, 0.25);
    if (r < disk_in) {
        // Falling gas speeds up, so it gets stretched thin and cools
        float thin = 0.03 / (0.03 + infall_speed(r));
        density *= thin;
        heat *= pow(thin, 0.25);
    }
    float heat_law = heat;
    if (cloudiness > 0.0) {
        float cloud = clouds(r, phi, middle, t);
        density *= exp(cloudiness * (cloud - 0.5 * cloudiness));
        heat *= clamp(1.0 + 0.07 * cloudiness * cloud, 0.6, 1.5);
    }

    float e = energy_in_gas(r, L, v_r);
    float shift = 1.0 / (energy * e);
    if (movie == 1) {
        // One temperature, no colour shift, and a soft inner edge
        density *= 1.6 * smoothstep(disk_start, 1.35 * disk_start, r);
        heat = heat / max(heat_law, 0.01) * (1.16 - 0.34 * r / disk_out);
        shift = 1.0;
        e = 1.0;
    }
    float amount = density * layer * r * r * abs(dt) * e;
    float caught = 1.0 - exp(-amount);
    light += clear * caught * glow(disk_kelvin * heat * shift)
             / glow(disk_kelvin).g;
    clear *= 1.0 - caught;
}

// ---- The star, the planet and the ship ----

// Where something in orbit was when the light went past
// (delay is negative: the past). phi_now is where it is at this moment.
vec3 orbit_place(float r, float phi_now, float drag, float delay) {
    float phi = phi_now + delay / (r * sqrt(r) + a) - drag;
    return r * vec3(cos(phi), sin(phi), 0.0);
}

// Light goes from A to B, both measured from the star's centre.
// Returns how far along it touches the star, from 0 to 1. 2 means it misses.
float meet_star(vec3 A, vec3 B) {
    vec3 d = B - A;
    float dd = dot(d, d);
    float Ad = dot(A, d);
    float inside = Ad * Ad - dd * (dot(A, A) - star_size * star_size);
    if (inside < 0.0) return 2.0;
    float part = (-Ad - sqrt(inside)) / dd;
    return (part >= 0.0 && part <= 1.0) ? part : 2.0;
}

// The ship is made of simple shapes. Each function answers one question:
// "how far is point p from my surface?" x points to the nose of the ship.

float rounded_tube(vec3 p, float back, float front, float radius) {
    p.x -= clamp(p.x, back, front);
    return length(p) - radius;
}

float box(vec3 p, vec3 half_size) {
    vec3 q = abs(p) - half_size;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// Returns the distance to the ship, and which part is closest:
// 1 hull, 2 cockpit, 3 tanks, 4 wings, 5 engine
vec2 ship(vec3 p) {
    // Build one wing and one tank, and repeat them 3 times around the hull
    float third = 2.0 * PI / 3.0;
    float angle = atan(p.z, p.y);
    float out_from_hull = length(p.yz);
    float w = mod(angle + 0.5 * third, third) - 0.5 * third;
    float t = mod(angle, third) - 0.5 * third;
    vec3 wing_p = vec3(p.x, out_from_hull * vec2(cos(w), sin(w)));
    vec3 tank_p = vec3(p.x, out_from_hull * vec2(cos(t), sin(t)));

    vec2 best = vec2(rounded_tube(p, -0.75, 0.62, 0.060), 1.0);

    float d = (length((p - vec3(0.72, 0.0, 0.0)) * vec3(0.55, 1.0, 1.0)) - 0.115);
    if (d < best.x) best = vec2(d, 2.0);

    d = rounded_tube(tank_p - vec3(0.0, 0.125, 0.0), -0.30, 0.22, 0.055);
    if (d < best.x) best = vec2(d, 3.0);

    // Wings lean backwards: the further out, the further back
    vec3 q = wing_p - vec3(-0.38 - 0.55 * wing_p.y, 0.34, 0.0);
    d = 0.8 * box(q, vec3(0.13 - 0.12 * wing_p.y, 0.29, 0.006));
    if (d < best.x) best = vec2(d, 4.0);

    // The engine bell gets wider towards the back
    float bell = 0.075 - 0.35 * (p.x + 0.78);
    d = 0.8 * max(out_from_hull - bell, abs(p.x + 0.86) - 0.09);
    if (d < best.x) best = vec2(d, 5.0);
    return best;
}

vec3 ship_color(vec3 p, float part, vec3 to_hole, vec3 to_camera) {
    // The surface points in the direction where the distance grows fastest
    vec2 e = vec2(0.002, 0.0);
    vec3 normal = normalize(vec3(ship(p + e.xyy).x - ship(p - e.xyy).x,
                                 ship(p + e.yxy).x - ship(p - e.yxy).x,
                                 ship(p + e.yyx).x - ship(p - e.yyx).x));
    vec3 paint = part == 2.0 ? vec3(0.10, 0.12, 0.15)
               : part == 3.0 ? vec3(0.55, 0.42, 0.24)
               : part == 4.0 ? vec3(0.16, 0.17, 0.20)
               : part == 5.0 ? vec3(0.22) : vec3(0.62, 0.62, 0.60);
    // Thin dark lines between the metal plates
    float plates = min(abs(fract(p.x * 11.0) - 0.5), 0.10) / 0.10;
    paint *= 0.55 + 0.45 * plates;

    // The disk is a big lamp, so its light reaches a bit around the corner
    float facing = dot(normal, to_hole);
    float lit = pow(clamp((facing + 0.35) / 1.35, 0.0, 1.0), 1.5);
    vec3 warm = glow(MOVIE_KELVIN) / glow(MOVIE_KELVIN).g;
    // Edges catch the light behind the ship and shine
    float edge = pow(1.0 - max(dot(normal, to_camera), 0.0), 3.0);
    float behind = clamp(0.8 + facing, 0.0, 1.0);
    vec3 light = lamp * paint * (1.2 * lit * warm + 1.3 * edge * behind * warm
                                 + vec3(0.10, 0.13, 0.18));

    // Lamps on board
    float side = atan(p.z, p.y);
    if (part == 1.0 && fract(p.x * 22.0) < 0.35 && abs(fract(side / PI * 3.0) - 0.5) < 0.07)
        light += lamp * vec3(1.6, 1.15, 0.6);                      // windows
    if (part == 2.0 && abs(p.x - 0.80) < 0.022)
        light += lamp * vec3(1.6, 1.25, 0.75);                     // cockpit
    if (part == 5.0 && normal.x < -0.6)
        light += lamp * vec3(2.5, 6.0, 14.0);                      // engine
    if (part == 4.0 && length(p.yz) > 0.605)
        light += lamp * vec3(6.0, 0.5, 0.3) * blink;               // wing tips
    return light;
}

// Does the light from A to B (measured from the ship's centre) touch the ship?
// We walk along the line. "How far is the ship?" is always a safe step size.
bool meet_ship(vec3 A, vec3 B, mat3 to_ship, out vec3 spot, out float part) {
    vec3 from = to_ship * A / ship_size;
    vec3 d = to_ship * B / ship_size - from;
    float len = length(d);
    d /= len;
    float middle = -dot(from, d);
    float miss = dot(from, from) - middle * middle;
    if (miss > 1.1) return false;               // not even close
    float around = sqrt(1.1 - miss);
    float s = max(middle - around, 0.0);
    float end = min(middle + around, len);
    for (int i = 0; i < 60 && s < end; i++) {
        spot = from + s * d;
        vec2 near = ship(spot);
        if (near.x < 0.0015) { part = near.y; return true; }
        s += 0.9 * near.x;
    }
    return false;
}

void main() {
    // --- Which way does this pixel look? x right, y up, z forward ---
    vec2 p = 2.0 * gl_FragCoord.xy / size - 1.0;
    vec3 d = normalize(vec3(p.x * zoom, p.y * zoom * size.y / size.x, 1.0));
    d.xy = vec2(cos(roll) * d.x - sin(roll) * d.y, sin(roll) * d.x + cos(roll) * d.y);
    d = vec3(d.x, cos(look.y) * d.y + sin(look.y) * d.z,
                  cos(look.y) * d.z - sin(look.y) * d.y);
    d = vec3(cos(look.x) * d.x + sin(look.x) * d.z, d.y,
             cos(look.x) * d.z - sin(look.x) * d.x);
    // The light travels the opposite way: out of the picture, into the camera
    float n_r = d.z;
    float n_theta = d.y;
    float n_phi = -d.x;

    // --- A moving camera sees light from other directions, like rain that
    //     seems to come from the front when you run (exact, from relativity)
    float gamma = 1.0 / sqrt(1.0 - fall_speed * fall_speed);
    float boost = gamma * (1.0 - fall_speed * n_r);
    n_r = gamma * (n_r - fall_speed);

    // --- Kerr metric at the camera ---
    float r = cam_r;
    float s = sin(cam_theta);
    float c = cos(cam_theta);
    float sigma = r * r + a * a * c * c;
    float delta = r * r - 2.0 * r + a * a;
    float A = (r * r + a * a) * (r * r + a * a) - delta * a * a * s * s;
    float ring_size = sqrt(A / sigma) * s;
    float energy = sqrt(sigma * delta / A) * boost
                   + 2.0 * a * r / A * ring_size * n_phi;
    float L = ring_size * n_phi / energy;

    // --- Starting position and speed ---
    float u = 1.0 / r;
    float v_u = -sqrt(sigma * delta) * n_r / energy / (r * r);
    vec3 n = vec3(s, 0.0, c);
    vec3 v_n = sqrt(sigma) * n_theta / energy * vec3(c, 0.0, -s)
               + vec3(0.0, L / s, 0.0);

    // --- Numbers that never change along the ray ---
    float S = dot(v_n, v_n) - a * a * c * c;
    float K = S - 2.0 * a * L + a * a;
    float w = a * a - a * L;

    float dt = -step_size / sqrt(60.0 + abs(S));    // minus: back in time
    // Each pixel looks at the clouds in a slightly different spot along each
    // step. Otherwise neighbours do it all together, and you see stripes.
    vec2 spot = gl_FragCoord.xy + 5.588 * grain;
    float where = fract(52.9829189 * fract(dot(spot, vec2(0.06711056, 0.00583715))));
    float drag = 0.0;
    float delay = 0.0;

    vec3 light = vec3(0.0);
    float clear_before;
    float clear = 1.0;              // 1 = nothing in the way yet
    out_sky = vec4(0.0);
    out_grid = vec4(NOWHERE);
    int crossings = 0;

    for (int i = 0; i < max_steps; i++) {
        float old_u = u;
        vec3 old_n = n;
        float old_drag = drag;
        float old_delay = delay;
        float drag_before = drag_speed(u, w);
        float time_before = time_speed(u, w, n.z, L);

        // Half a push, a full move, then the other half push (leapfrog)
        v_u += 0.5 * dt * push_on_u(u, K, w);
        v_n += 0.5 * dt * push_on_n(n, S);
        u += dt * v_u;
        n += dt * v_n;

        if (u > u_max) break;                       // fell in
        if (u <= 0.0) {                             // reached infinity
            n = normalize(n - u / v_u * v_n);
            float turn = drag + cam_phi;
            out_sky = vec4(cos(turn) * n.x - sin(turn) * n.y,
                           sin(turn) * n.x + cos(turn) * n.y, n.z, 1.0 / energy);
            break;
        }

        v_u += 0.5 * dt * push_on_u(u, K, w);
        v_n += 0.5 * dt * push_on_n(n, S);
        drag += 0.5 * dt * (drag_before + drag_speed(u, w));
        delay += 0.5 * dt * (time_before + time_speed(u, w, n.z, L));

        // Remember where we cross the plane of the disk, for the bent grid
        if (crossings < 2 && (old_n.z > 0.0) != (n.z > 0.0)) {
            float part = old_n.z / (old_n.z - n.z);
            vec3 hit = mix(old_n, n, part) / mix(old_u, u, part);
            float turn = mix(old_drag, drag, part) + cam_phi;
            vec2 place = vec2(cos(turn) * hit.x - sin(turn) * hit.y,
                              sin(turn) * hit.x + cos(turn) * hit.y);
            if (crossings == 0) out_grid.xy = place;
            else out_grid.zw = place;
            crossings++;
        }

        // Gas
        if (disk_on == 1) {
            float z0 = old_n.z / old_u;
            float z1 = n.z / u;
            // If we jump right through the thin layer, look at the clouds
            // exactly where we cross it. Otherwise use the random spot.
            float at = where;
            if (z0 * z1 < 0.0 && abs(z1 - z0) * u > thickness) at = z0 / (z0 - z1);
            float mid_r = 1.0 / mix(old_u, u, at);
            float reach = 4.0 * thickness * mid_r;
            if (mid_r < disk_out && (z0 * z1 < 0.0
                                     || min(abs(z0), abs(z1)) < reach)) {
                vec3 mid = mix(old_n, n, at);
                through_gas(mid_r, z0, z1,
                            atan(mid.y, mid.x) + mix(old_drag, drag, at) + cam_phi,
                            now + mix(old_delay, delay, at), dt, at,
                            -v_u * mid_r * mid_r, L, energy, light, clear);
                if (clear < 0.01) {
                    clear = 0.0;            // too foggy to see any further
                    if (grid_on == 0 || crossings == 2) break;
                }
            }
        }

        // Star: only check when we are at the right distance
        if (star_size > 0.0 && max(u, old_u) > 1.0 / (star_r + star_size)
                            && min(u, old_u) < 1.0 / (star_r - star_size)) {
            vec3 A = old_n / old_u - orbit_place(star_r, star_phi, old_drag, old_delay);
            vec3 B = n / u - orbit_place(star_r, star_phi, drag, delay);
            float part = meet_star(A, B);
            if (part <= 1.0) {
                vec3 surface = normalize(mix(A, B, part));
                float facing = max(-dot(surface, normalize(B - A)), 0.0);
                float spots = textureLod(noise, surface * 0.9, 0.0).r;
                clear_before = clear;
                clear = 0.0;
                if (movie == 1) {               // a dark planet, lit by the disk
                    vec3 to_hole = -normalize(orbit_place(star_r, star_phi, drag, delay));
                    float day = max(dot(surface, to_hole) + 0.08, 0.0);
                    vec3 ground = mix(vec3(0.10, 0.13, 0.17), vec3(0.34, 0.29, 0.24),
                                      smoothstep(-0.8, 0.9, spots));
                    float air = pow(1.0 - facing, 3.0);
                    light += clear_before * lamp
                             * (day * ground + 0.004 * ground
                                + (0.6 * day + 0.10) * air * vec3(1.0, 0.8, 0.6));
                    break;
                }
                float shift = 1.0 / (energy * energy_in_gas(star_r, L, 0.0));
                float kelvin = star_kelvin * (1.0 + 0.04 * spots) * shift;
                light += clear_before * star_brightness * (0.3 + 0.7 * facing)
                         * glow(kelvin) / glow(star_kelvin).g;
                break;
            }
        }

        // Ship: the same idea
        if (ship_size > 0.0 && max(u, old_u) > 1.0 / (ship_r + 1.1 * ship_size)
                            && min(u, old_u) < 1.0 / (ship_r - 1.1 * ship_size)) {
            vec3 place = orbit_place(ship_r, ship_phi, drag, delay);
            vec3 A = old_n / old_u - orbit_place(ship_r, ship_phi, old_drag, old_delay);
            vec3 B = n / u - place;
            // The ship's own three directions: nose, top and side
            vec3 outward = place / ship_r;
            vec3 nose = vec3(-outward.y, outward.x, 0.0);
            nose = normalize(nose - 0.35 * outward + vec3(0.0, 0.0, 0.06));
            vec3 top = normalize(cross(nose, outward));
            vec3 side = cross(nose, top);
            vec3 rolled = cos(ship_roll) * top + sin(ship_roll) * side;
            mat3 to_ship = transpose(mat3(nose, rolled, cross(nose, rolled)));
            vec3 spot;
            float part;
            if (meet_ship(A, B, to_ship, spot, part)) {
                light += clear * ship_color(spot, part, to_ship * -outward,
                                            normalize(to_ship * (A - B)));
                clear = 0.0;
                break;
            }
        }
    }
    out_light = vec4(min(light, vec3(1000.0)), clear);
}
"""

PAINT = SHARED + """
uniform sampler2D light_map;    // the three pictures that TRACE made
uniform sampler2D sky_map;
uniform sampler2D grid_map;
uniform sampler2D milky_way;
uniform sampler2D stars;        // one possible star per small patch of sky
uniform vec2 size;
uniform float zoom;
uniform float exposure;
uniform float sky_brightness;
uniform float star_dot;     // radius of a star in the sky
uniform int grid_on;
uniform int sky_lines_on;
out vec4 color;

const float NOWHERE = 1.0e6;

// The change from this pixel to the next one. We look at both neighbours
// and take the smaller change, which avoids jumps at edges.
vec3 sky_change(ivec2 here, ivec2 side, vec3 dir) {
    vec4 after = texelFetch(sky_map, here + side, 0);
    vec4 before = texelFetch(sky_map, here - side, 0);
    vec3 d1 = after.w > 0.0 ? after.xyz - dir : vec3(9.0);
    vec3 d2 = before.w > 0.0 ? dir - before.xyz : vec3(9.0);
    return dot(d1, d1) < dot(d2, d2) ? d1 : d2;
}

// How strongly a line shows here. "x" counts squares, "change" is how much
// x changes from pixel to pixel.
float line(float x, vec2 change) {
    float width = 1.1 * size.x / 1280.0;
    float per_pixel = length(change) + 1.0e-6;
    float away = abs(fract(x - 0.5) - 0.5) / per_pixel;
    return (1.0 - smoothstep(0.3 * width, 1.3 * width, away))
           * (1.0 - smoothstep(0.08, 0.35, per_pixel * width));
}

vec2 smaller(vec2 p, vec2 q) {
    return dot(p, p) < dot(q, q) ? p : q;
}

float bent_grid(ivec2 here, int which) {
    vec4 h = texelFetch(grid_map, here, 0);
    vec4 r = texelFetch(grid_map, here + ivec2(1, 0), 0);
    vec4 l = texelFetch(grid_map, here - ivec2(1, 0), 0);
    vec4 t = texelFetch(grid_map, here + ivec2(0, 1), 0);
    vec4 b = texelFetch(grid_map, here - ivec2(0, 1), 0);
    vec2 place = which == 0 ? h.xy : h.zw;
    if (place.x > 0.5 * NOWHERE) return 0.0;
    vec2 dx = which == 0 ? smaller(r.xy - h.xy, h.xy - l.xy)
                         : smaller(r.zw - h.zw, h.zw - l.zw);
    vec2 dy = which == 0 ? smaller(t.xy - h.xy, h.xy - b.xy)
                         : smaller(t.zw - h.zw, h.zw - b.zw);
    float side = 2.5;
    float lines = max(line(place.x / side, vec2(dx.x, dy.x) / side),
                      line(place.y / side, vec2(dx.y, dy.y) / side));
    return lines * (1.0 - smoothstep(28.0, 45.0, length(place)));
}

void main() {
    ivec2 here = ivec2(gl_FragCoord.xy);
    vec4 gas = texelFetch(light_map, here, 0);
    vec4 sky = texelFetch(sky_map, here, 0);
    vec3 behind = vec3(0.0);

    if (sky.w > 0.0 && gas.a > 0.0) {
        vec3 dir = sky.xyz;
        float shift = sky.w;
        vec3 jx = sky_change(here, ivec2(1, 0), dir);
        vec3 jy = sky_change(here, ivec2(0, 1), dir);
        float phi = atan(dir.y, dir.x);
        float theta = acos(clamp(dir.z, -1.0, 1.0));
        vec2 where = vec2(phi / (2.0 * PI), theta / PI);

        // Milky Way: shift^4 is how brightness changes with colour shift
        behind = textureLod(milky_way, where, 0.0).rgb * min(pow(shift, 4.0), 50.0);

        // --- Stars ---
        // Two arrows along the sky, and how the view moves along them when
        // we go one pixel to the right (rx) or one pixel up (ry)
        vec3 first = normalize(cross(dir, abs(dir.z) < 0.9 ? vec3(0.0, 0.0, 1.0)
                                                          : vec3(1.0, 0.0, 0.0)));
        vec3 second = cross(dir, first);
        vec2 rx = vec2(dot(jx, first), dot(jx, second));
        vec2 ry = vec2(dot(jy, first), dot(jy, second));

        // A star is a soft round dot in the sky, seen through a soft round
        // camera dot. Together they make a soft oval, described by a, b, c.
        // Near the ring this oval gets stretched into an arc.
        float blur = 0.75 * size.x / 1280.0;             // camera dot, in pixels
        float dot2 = star_dot * star_dot;
        float a = blur * blur * (rx.x * rx.x + ry.x * ry.x) + dot2;
        float b = blur * blur * (rx.x * rx.y + ry.x * ry.y);
        float c = blur * blur * (rx.y * rx.y + ry.y * ry.y) + dot2;
        float oval = max(a * c - b * b, dot2 * dot2);    // guards against rounding
        // The same light in a smaller patch of sky looks brighter
        vec2 p = (2.0 * gl_FragCoord.xy / size - 1.0) * zoom;
        p.y *= size.y / size.x;
        float normal_area = pow(2.0 * zoom / size.x, 2.0) * pow(1.0 + dot(p, p), -1.5);
        float magnify = (blur * blur * normal_area + dot2) / sqrt(oval);

        ivec2 patches = textureSize(stars, 0);
        ivec2 mine = ivec2(floor(where * vec2(patches)));
        int reach = int(clamp(ceil(1.0 / max(sin(theta), 0.01)), 1.0, 4.0));
        // Next to the disk's edge there may be no neighbour to compare with
        bool neighbours_ok = max(dot(jx, jx), dot(jy, jy)) < 0.05;
        for (int j = -1; j <= 1 && neighbours_ok; j++)
        for (int i = -reach; i <= reach; i++) {
            ivec2 spot = mine + ivec2(i, j);
            if (spot.y < 0 || spot.y >= patches.y) continue;
            ivec2 wrapped = ivec2((spot.x + 2 * patches.x) % patches.x, spot.y);
            vec4 star = texelFetch(stars, wrapped, 0);
            if (star.z <= 0.0) continue;
            vec2 at = (vec2(spot) + star.xy) / vec2(patches) * vec2(2.0 * PI, PI);
            vec3 gap = vec3(sin(at.y) * cos(at.x), sin(at.y) * sin(at.x),
                            cos(at.y)) - dir;
            float g1 = dot(gap, first), g2 = dot(gap, second);
            float away = (c * g1 * g1 - 2.0 * b * g1 * g2 + a * g2 * g2) / oval;
            float spread = exp(-0.5 * away);
            behind += star.z * magnify * spread
                      * glow(star.w * shift) / glow(star.w).g;
        }

        behind *= sky_brightness;

        if (sky_lines_on == 1) {
            float flat_r = max(length(dir.xy), 0.001);
            vec3 north = vec3(-dir.z * dir.xy / flat_r, flat_r);
            vec3 east = vec3(-dir.y, dir.x, 0.0) / flat_r;
            float side = PI / 12.0;                              // 15 degrees
            vec2 up = vec2(dot(jx, north), dot(jy, north)) / side;
            vec2 across = vec2(dot(jx, east), dot(jy, east)) / side / flat_r;
            float lines = max(line(theta / side, up),
                              flat_r > 0.05 ? line(phi / side, across) : 0.0);
            behind += lines * vec3(1.0, 0.55, 0.15) * 1.2 / exposure;
        }
    }

    vec3 light = gas.rgb + gas.a * behind;
    if (grid_on == 1) {
        float lines = max(bent_grid(here, 0), 0.6 * bent_grid(here, 1));
        light += lines * vec3(0.10, 0.65, 1.0) * 1.2 / exposure;
    }
    color = vec4(min(light, vec3(1000.0)), 1.0);
}
"""

SHOW = """
#version 330 core
uniform sampler2D picture;
uniform vec4 area;          // where the picture goes: x, y, width, height
uniform float exposure;
uniform float glow_amount;
uniform int movie;
uniform float movie_height; // how much of the height the cinema bars leave
uniform float film_grain;
uniform float frame;
out vec4 color;

// A soft, blurry look at the picture. Level 1 is a copy of half the size,
// level 2 a quarter, and so on. The weights (a "cubic B-spline") blend the
// pixels of the small copy so smoothly that you can't see its blocks.
vec3 blurry(vec2 where, int level) {
    vec2 pixels = vec2(textureSize(picture, level));
    vec2 p = where * pixels - 0.5;
    vec2 f = fract(p);
    p -= f;
    vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    vec2 w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    vec2 w3 = f * f * f / 6.0;
    vec2 w2 = 1.0 - w0 - w1 - w3;
    vec2 near = w0 + w1, far = w2 + w3;
    vec2 a = (p - 0.5 + w1 / near) / pixels;
    vec2 b = (p + 1.5 + w3 / far) / pixels;
    float l = float(level);
    return near.y * (near.x * textureLod(picture, vec2(a.x, a.y), l).rgb
                     + far.x * textureLod(picture, vec2(b.x, a.y), l).rgb)
           + far.y * (near.x * textureLod(picture, vec2(a.x, b.y), l).rgb
                      + far.x * textureLod(picture, vec2(b.x, b.y), l).rgb);
}

void main() {
    vec2 where = (gl_FragCoord.xy - area.xy) / area.zw;
    vec3 light = textureLod(picture, where, 0.0).rgb;

    // Camera glow: mix in blurrier and blurrier copies
    int first = int(round(log2(float(textureSize(picture, 0).x) / 1280.0))) + 1;
    vec3 soft = vec3(0.0);
    for (int i = 0; i < 6; i++) soft += blurry(where, first + i) / 6.0;
    light = mix(light, soft, glow_amount);

    // Film likes warm colours
    if (movie == 1) light *= vec3(1.14, 0.93, 0.66);

    // Like your eyes: when everything is very bright, turn it down
    vec3 average = textureLod(picture, vec2(0.5), 20.0).rgb;
    light *= exposure / (1.0 + 3.0 * exposure * dot(average, vec3(0.33)));

    // Film-like curve: keeps detail in both the bright and the dark parts
    light = light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14);
    light = pow(clamp(light, 0.0, 1.0), vec3(1.0 / 2.2));
    // A tiny bit of grain hides stripes in dark areas. Film has more of it.
    float grain = fract(sin(dot(gl_FragCoord.xy + 7.13 * frame,
                                vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    light += grain * (1.0 / 255.0 + film_grain * (0.3 + light) * (1.1 - light));
    if (movie == 1 && abs(where.y - 0.5) > 0.5 * movie_height) light = vec3(0.0);
    color = vec4(light, 1.0);
}
"""


# ---------------- MAKING THE CLOUDS AND THE SKY ----------------

def make_noise(n=96):
    """A cube of cloudy randomness that repeats without visible seams."""
    rng = np.random.default_rng(3)
    cube = np.zeros((n, n, n))
    for blur, strength in [(7, 1.0), (3.5, 0.7), (1.7, 0.45), (0.8, 0.25)]:
        layer = gaussian_filter(rng.normal(size=(n, n, n)), blur, mode="wrap")
        cube += strength * layer / layer.std()
    return ((cube - cube.mean()) / cube.std()).astype("f2")


def make_stars(wide=1024, high=512):
    """One possible star per patch: x, y inside it, brightness, temperature."""
    rng = np.random.default_rng(11)
    stars = np.zeros((high, wide, 4), "f4")
    stars[:, :, :2] = rng.uniform(0, 1, (high, wide, 2))
    # Few bright stars, many faint ones, as in the real sky
    stars[:, :, 2] = np.minimum(0.005 * rng.uniform(0, 1, (high, wide))**-0.75, 3)
    stars[:, :, 3] = np.clip(np.exp(rng.normal(8.75, 0.35, (high, wide))),
                             2800, 20000)
    # Patches are narrower near the poles, so fewer of them get a star
    theta = (np.arange(high) + 0.5) / high * np.pi
    empty = rng.uniform(0, 1, (high, wide)) > 0.30 * np.sin(theta)[:, None]
    stars[empty] = 0
    return stars


def add_galaxies(sky, count=1400):
    """Small distant galaxies. Gravity stretches these into long arcs, just
    like in real Hubble pictures. (Drawn much bigger than real ones.)"""
    rng = np.random.default_rng(21)
    high, wide = sky.shape[:2]
    for i in range(count):
        theta = np.arccos(rng.uniform(-0.98, 0.98))
        row, col = theta / np.pi * high, rng.uniform(0, wide)
        size = min(1.6 + 1.6 * rng.pareto(2.0), 9)          # in sky pixels
        flat = rng.uniform(0.25, 1.0)
        lean = rng.uniform(0, np.pi)
        stretch = 1 / np.sin(theta)                    # the map is wider near the poles
        reach_y, reach_x = int(4 * size) + 1, int(4 * size * stretch) + 1
        rows = np.arange(int(row) - reach_y, int(row) + reach_y + 1)
        cols = np.arange(int(col) - reach_x, int(col) + reach_x + 1)
        y = (rows - row)[:, None]
        x = ((cols - col) / stretch)[None, :]
        along = np.cos(lean) * x + np.sin(lean) * y
        across = (np.cos(lean) * y - np.sin(lean) * x) / flat
        r = np.sqrt(along**2 + across**2) / size
        shape = np.exp(-1.6 * r) + 1.5 * np.exp(-(3 * r)**2)
        color = [1.0, 0.78, 0.55] if rng.uniform() < 0.55 else [0.6, 0.78, 1.0]
        light = 0.045 * rng.uniform(0.4, 1.6) * shape[:, :, None] * color
        ok = (rows >= 0) & (rows < high)
        sky[np.ix_(rows[ok], cols % wide)] += light[ok]
    return sky


def make_milky_way(wide=4096, high=2048):
    rng = np.random.default_rng(5)

    def cloudy(blurs):
        total = np.zeros((high, wide))
        for blur in blurs:
            # Very blurry layers don't need many pixels: make them small,
            # then enlarge. That's much faster.
            shrink = 8 if blur > 20 else 4 if blur > 9 else 2 if blur > 4 else 1
            layer = gaussian_filter(rng.normal(size=(high // shrink, wide // shrink)),
                                    blur / shrink, mode=("nearest", "wrap"))
            layer = zoom(layer, shrink, order=1, mode="grid-wrap", grid_mode=True)
            total += layer / layer.std()
        return total / np.sqrt(len(blurs))

    theta = ((np.arange(high) + 0.5) / high * np.pi)[:, None]
    phi = ((np.arange(wide) + 0.5) / wide * 2 * np.pi)[None, :]
    x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    # Tilt the band so it isn't lined up with the disk
    tilt = np.radians(62)
    above = z * np.cos(tilt) + y * np.sin(tilt)      # distance from the band
    toward_center = np.clip(-x, 0, 1)

    clouds = cloudy([70, 34, 16, 8, 4])
    dust = cloudy([44, 22, 10, 5, 2.5])
    width = 0.10 + 0.10 * toward_center**4
    band = np.exp(-np.abs(above) / width) * np.exp(0.75 * clouds)
    band *= 0.5 + 1.6 * toward_center**3
    lanes = np.clip(1.1 * dust + 0.6, 0, 3) * np.exp(-(above / 0.07)**2)
    band = band[:, :, None] * np.exp(-lanes[:, :, None] * [0.8, 1.0, 1.2])
    band = band * [1.0, 0.88, 0.76] * 0.016
    # Faint blue and pink gas clouds, so there is something to see everywhere
    gas = np.clip(cloudy([110, 50, 24, 12, 6]) - 0.35, 0, None)**1.5
    tint = np.clip(0.65 + 0.35 * cloudy([160, 90]), 0, 1)[:, :, None]
    gas = gas[:, :, None] * (tint * [0.35, 0.60, 1.0] + (1 - tint) * [1.0, 0.42, 0.5])
    sky = band + 0.007 * gas + np.array([0.7, 0.8, 1.0]) * 0.0006
    return add_galaxies(sky).astype("f4")


# ---------------- PYTHON SIDE: TALKING TO THE GRAPHICS CHIP ----------------

def set_values(program, **values):
    for name, value in values.items():
        program[name] = value


def make_texture(ctx, size, parts, kind, smooth, data=None):
    make = ctx.texture3d if len(size) == 3 else ctx.texture
    texture = make(size, parts, data, dtype=kind, alignment=1)
    look = moderngl.LINEAR if smooth else moderngl.NEAREST
    texture.filter = (look, look)
    return texture


def set_up_graphics(ctx):
    gpu = SimpleNamespace(ctx=ctx, targets={})
    for name, code in [("trace", TRACE), ("paint", PAINT), ("show", SHOW)]:
        program = ctx.program(COVER_EVERYTHING, code)
        setattr(gpu, name, program)
        setattr(gpu, name + "_all", ctx.vertex_array(program, []))

    noise = make_noise()
    gpu.noise = make_texture(ctx, noise.shape, 1, "f2", True, noise.tobytes())
    stars = make_stars()
    gpu.stars = make_texture(ctx, stars.shape[1::-1], 4, "f4", False,
                             stars.tobytes())
    band = make_milky_way()
    gpu.milky_way = make_texture(ctx, band.shape[1::-1], 3, "f2", True,
                                 band.astype("f2").tobytes())
    gpu.milky_way.repeat_y = False
    return gpu


def get_target(gpu, size):
    """The invisible pictures we draw into. Made the first time we need them."""
    if size not in gpu.targets:
        ctx = gpu.ctx
        t = SimpleNamespace()
        t.light = make_texture(ctx, size, 4, "f2", False)
        t.sky = make_texture(ctx, size, 4, "f4", False)
        t.grid = make_texture(ctx, size, 4, "f4", False)
        for texture in (t.light, t.sky, t.grid):
            texture.repeat_x = texture.repeat_y = False
        t.trace_buffer = ctx.framebuffer([t.light, t.sky, t.grid])
        t.picture = make_texture(ctx, size, 4, "f2", True)
        t.picture.repeat_x = t.picture.repeat_y = False
        t.paint_buffer = ctx.framebuffer([t.picture])
        gpu.targets[size] = t
    return gpu.targets[size]


def lens_zoom(view):
    lens = WIDE_LENS if view.wide else MOVIE_LENS if view.movie else LENS
    return np.tan(np.radians(lens) / 2)


def last_orbit(spin):
    """Energy and spin of gas on the last stable orbit. It keeps them
    while it falls in."""
    r = disk_inner_radius(spin)
    bottom = r**0.75 * np.sqrt(r**1.5 - 3 * r**0.5 + 2 * spin)
    energy = (r**1.5 - 2 * r**0.5 + spin) / bottom
    L = (r**2 - 2 * spin * r**0.5 + spin**2) / bottom
    return energy, L


def camera_fall_speed(view):
    """Speed of someone who fell from very far away, as seen by someone
    who hovers right here. Reaches 1 (light speed) at the horizon."""
    if not view.falling:
        return 0.0
    r, a, theta = view.distance, view.spin, np.radians(view.angle)
    sigma = r**2 + a**2 * np.cos(theta)**2
    delta = r**2 - 2 * r + a**2
    A = (r**2 + a**2)**2 - delta * a**2 * np.sin(theta)**2
    return np.sqrt(1 - sigma * delta / A)


def exposure_now(view):
    return view.exposure * (MOVIE_EXPOSURE if view.movie else 1.0)


def ship_angle(view):
    """Where the ship is in its orbit. It moves at the correct speed."""
    return 0.45 + view.clock / (SHIP_DISTANCE**1.5 + view.spin)


def trace(gpu, view, size, step, strip=0, strips=1):
    """Run TRACE on the whole picture, or on just one horizontal strip."""
    gas_energy, gas_L = last_orbit(view.spin)
    star_speed = 1 / (STAR_DISTANCE**1.5 + view.spin)
    set_values(
        gpu.trace, size=size, zoom=lens_zoom(view),
        look=(view.look_x + (np.pi if view.look_back else 0), view.look_y),
        roll=view.roll % (2 * np.pi), a=view.spin, cam_r=view.distance,
        cam_theta=np.radians(view.angle + 0.03), cam_phi=view.turn,
        fall_speed=camera_fall_speed(view), now=view.clock,
        u_max=1 / (horizon_radius(view.spin) * 1.005),
        step_size=step, max_steps=int(50 / step), grain=view.frame % 64,
        grid_on=int(view.grid), disk_on=int(view.disk),
        disk_in=disk_inner_radius(view.spin),
        disk_out=DISK_OUTER,
        thickness=MOVIE_THICKNESS if view.movie else DISK_THICKNESS, opacity=DISK_OPACITY,
        disk_kelvin=MOVIE_TEMPERATURE if view.movie else DISK_TEMPERATURE,
        movie=int(view.movie), disk_start=MOVIE_DISK_START,
        cloud_shape=(1.0, 5.0, 1.2) if view.movie else (2.0, 2.0, 2.5),
        ship_r=SHIP_DISTANCE, ship_size=SHIP_SIZE if view.ship else 0.0,
        ship_phi=(ship_angle(view) - view.turn) % (2 * np.pi),
        ship_roll=0.5 + 0.02 * view.clock, lamp=1.0 if view.movie else 0.2,
        blink=1.0 if view.clock % 14 < 3 else 0.05,
        cloudiness=CLOUDS if view.clouds else 0.0,
        gas_energy=gas_energy, gas_L=gas_L, noise=0,
        star_r=STAR_DISTANCE, star_size=(PLANET_SIZE if view.movie else STAR_SIZE) if view.star else 0.0,
        star_phi=(0.95 + star_speed * view.clock - view.turn) % (2 * np.pi),
        star_kelvin=STAR_TEMPERATURE, star_brightness=STAR_BRIGHTNESS)
    gpu.noise.use(0)

    width, height = size
    bottom = height * strip // strips
    top = height * (strip + 1) // strips
    buffer = get_target(gpu, size).trace_buffer
    buffer.use()
    buffer.scissor = (0, bottom, width, top - bottom)
    gpu.trace_all.render(moderngl.TRIANGLES, vertices=3)


def paint(gpu, view, size):
    target = get_target(gpu, size)
    textures = [("light_map", target.light), ("sky_map", target.sky),
                ("grid_map", target.grid), ("milky_way", gpu.milky_way),
                ("stars", gpu.stars)]
    for number, (name, texture) in enumerate(textures):
        texture.use(number)
        gpu.paint[name] = number
    set_values(gpu.paint, size=size, zoom=lens_zoom(view),
               exposure=exposure_now(view),
               sky_brightness=MOVIE_SKY if view.movie else 1.0,
               star_dot=np.radians(STAR_DOT) / 2, grid_on=int(view.grid),
               sky_lines_on=int(view.sky_lines))
    target.paint_buffer.use()
    gpu.paint_all.render(moderngl.TRIANGLES, vertices=3)
    target.picture.build_mipmaps()             # smaller copies, for the glow


def show(gpu, view, size, screen, screen_size):
    """Draw the finished picture, with black bars if the shape differs."""
    w, h = screen_size
    scale = min(w / size[0], h / size[1])
    pic_w, pic_h = int(size[0] * scale), int(size[1] * scale)
    area = ((w - pic_w) // 2, (h - pic_h) // 2, pic_w, pic_h)

    screen.use()
    screen.viewport = (0, 0, w, h)
    screen.clear(0, 0, 0)
    screen.viewport = area
    picture = get_target(gpu, size).picture
    picture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    picture.use(0)
    set_values(gpu.show, picture=0, area=area, exposure=exposure_now(view),
               glow_amount=MOVIE_GLOW if view.movie else CAMERA_GLOW,
               movie=int(view.movie),
               movie_height=size[0] / size[1] / MOVIE_SHAPE,
               film_grain=FILM_GRAIN if view.movie else 0.0,
               frame=view.frame % 64)
    gpu.show_all.render(moderngl.TRIANGLES, vertices=3)


def save_picture(gpu, view, size):
    texture = gpu.ctx.texture(size, 4)
    buffer = gpu.ctx.framebuffer([texture])
    show(gpu, view, size, buffer, size)
    image = np.frombuffer(texture.read(), np.uint8).reshape(size[1], size[0], 4)
    name = time.strftime("deep_%H%M%S.png")
    plt.imsave(name, image[::-1, :, :3].copy())   # rows are stored upside down
    print(f"Saved {name}")
    buffer.release()
    texture.release()


# ---------------- MOVING THROUGH SPACE AND TIME ----------------

def starting_view():
    return SimpleNamespace(
        spin=0.6, distance=58.0, angle=86.0, turn=0.6, exposure=10.0,
        look_x=0.0, look_y=0.0, roll=0.0, look_back=False, wide=False,
        falling=False, climb_to=58.0, clock=0.0, paused=False,
        movie=True, ship=True, chase=False, before_chase=None, chase_side=0.0, drift=0.0,
        quality=2, auto_quality=True,
        star=True, disk=True, clouds=True, grid=False, sky_lines=False,
        changed=True, save=False, frame=0)


def closest(view):
    return horizon_radius(view.spin) * 1.03


def move_time(view, seconds):
    """Let time pass. Close to the hole we switch to slow motion."""
    tau = TIME_SPEED * seconds * min(1.0, view.distance / 25)
    if view.movie:
        tau *= 0.5                             # big things look slow
    if not view.falling:
        view.clock += tau
        if view.chase:
            # Stay next to the ship. (We ignore that our own speed, about 17%
            # of light speed, would shift the view a little.)
            view.turn = ship_angle(view) + view.chase_side
        elif view.movie:
            # A slow, floating camera
            view.drift += seconds
            view.distance += 0.30 * np.cos(0.16 * view.drift) * seconds
            view.angle += 0.12 * np.sin(0.11 * view.drift) * seconds
            view.turn += 0.012 * seconds       # makes the sky flow around the hole
        return

    # The exact path of something dropped from very far away.
    # tau is the time on your own watch, clock is the time far away.
    a = view.spin
    c2 = np.cos(np.radians(view.angle))**2
    for i in range(10):                        # 10 small steps per frame
        r = view.distance
        sigma = r**2 + a**2 * c2
        delta = r**2 - 2 * r + a**2
        A = (r**2 + a**2)**2 - delta * a**2 * (1 - c2)
        view.distance -= np.sqrt(2 * r * (r**2 + a**2)) / sigma * tau / 10
        view.clock += A / (sigma * delta) * tau / 10
        view.turn += 2 * a * r / (sigma * delta) * tau / 10
        if view.distance <= closest(view):
            view.distance = closest(view)
            view.paused = True
            print("Paused just above the horizon. "
                  "V: look behind you   F: climb back out   R: reset")
            break


def connect_controls(window, view):
    mouse = SimpleNamespace(x=0.0, y=0.0)

    def on_mouse_move(window, x, y):
        dx, dy = x - mouse.x, y - mouse.y
        mouse.x, mouse.y = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) != glfw.PRESS:
            return
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                 or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if shift:
            view.look_x -= 0.003 * dx
            view.look_y = float(np.clip(view.look_y + 0.003 * dy, -1.5, 1.5))
        else:
            view.turn -= 0.006 * dx
            view.chase_side -= 0.0006 * dx
            tilt = 0.02 if view.chase else 0.25
            view.angle = float(np.clip(view.angle - tilt * dy, 3, 177))
        view.changed = True

    def on_scroll(window, dx, dy):
        if view.falling:
            return
        # Slow down near the horizon, so you can creep up to it
        edge = horizon_radius(view.spin)
        gap = (view.distance - edge) * np.exp(-0.05 * dy)
        view.distance = float(np.clip(edge + gap, closest(view), 200))
        view.changed = True

    def chase_or_leave():
        """Fly along with the ship, or go back to where we were."""
        if view.chase:
            view.chase = False
            view.distance, view.angle, view.turn = view.before_chase
        else:
            view.before_chase = (view.distance, view.angle, view.turn)
            view.chase, view.ship, view.falling = True, True, False
            view.distance, view.angle = SHIP_DISTANCE + 6.5, 89.0
            view.chase_side = -0.02
            view.turn = ship_angle(view) + view.chase_side
        view.look_x = view.look_y = 0.0
        view.paused = False

    def fall_or_climb():
        view.chase = False
        if view.falling:
            view.falling = False
            view.distance = view.climb_to
        else:
            view.falling = True
            view.climb_to = view.distance
        view.paused = False

    def on_key(window, key, code, action, mods):
        if action != glfw.PRESS:
            return
        # The letter printed on the key, also on French keyboards
        letter = glfw.get_key_name(key, code) or ""
        switches = {"m": "movie", "e": "ship", "t": "star", "d": "disk",
                    "p": "clouds", "g": "grid", "l": "sky_lines",
                    "v": "look_back", "o": "wide"}
        if letter in switches:
            name = switches[letter]
            setattr(view, name, not getattr(view, name))
        elif letter == "c":
            chase_or_leave()
        elif letter == "f":
            fall_or_climb()
        elif key == glfw.KEY_SPACE:
            view.paused = not view.paused
        elif letter == "s":
            view.save = True
            return                              # nothing on screen changes
        elif letter == "r":
            quality, auto = view.quality, view.auto_quality
            view.__dict__.update(starting_view().__dict__)
            view.quality, view.auto_quality = quality, auto
        elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
            view.quality = key - glfw.KEY_1
            view.auto_quality = False
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        view.changed = True

    glfw.set_cursor_pos_callback(window, on_mouse_move)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_key_callback(window, on_key)


def read_held_keys(window, view, seconds):
    """Arrow keys work for as long as you hold them down."""
    def held(key):
        return glfw.get_key(window, key) == glfw.PRESS

    change = 0.3 * seconds * (held(glfw.KEY_UP) - held(glfw.KEY_DOWN))
    if change != 0:
        view.spin = float(np.clip(view.spin + change, 0, 0.99))
        view.distance = max(view.distance, closest(view))
        view.changed = True

    brighter = held(glfw.KEY_RIGHT) - held(glfw.KEY_LEFT)
    exposure = view.exposure * np.exp(1.5 * seconds * brighter)
    view.exposure = float(np.clip(exposure, 0.05, 200))


# ---------------- MAIN LOOP ----------------

def open_window():
    if not glfw.init():
        raise RuntimeError("Could not start the window system")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)   # macOS insists
    window = glfw.create_window(1280, 720, "Black hole", None, None)
    if not window:
        raise RuntimeError("Could not open a window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    return window


def title(view, fps, size):
    look = "MOVIE" if view.movie else "REAL"
    text = (f"{look} | {fps:.0f} fps, {size[1]}p | spin {view.spin:.2f} | "
            f"distance {view.distance:.1f} | angle {view.angle:.0f}")
    if view.falling:
        text += f" | FALLING at {100 * camera_fall_speed(view):.0f}% of light speed"
    if view.paused:
        text += " | paused"
    return text


def main():
    window = open_window()
    print("Making the clouds and the sky...")
    gpu = set_up_graphics(moderngl.create_context(require=330))
    print("Graphics chip:", gpu.ctx.info["GL_RENDERER"])

    view = starting_view()
    connect_controls(window, view)

    strips_done = 0             # how much of the sharp picture is ready
    last_change = 0.0
    last_time = glfw.get_time()
    title_time, title_frames = last_time, 0
    live_time, live_frames, was_live = 0.0, 0, False
    slow = 0

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        seconds = now - last_time
        last_time = now
        if was_live:
            live_time += seconds
            live_frames += 1

        glfw.poll_events()
        read_held_keys(window, view, min(seconds, 0.1))
        if not view.paused:
            move_time(view, min(seconds, 0.1))
            view.changed = True                 # gas, star or camera moved

        # 1. TRACE: quick picture while things move, sharp one when paused
        live_size = MOVING_SIZES[view.quality]
        was_live = view.changed
        if view.changed:
            view.frame += 1
            trace(gpu, view, live_size, MOVING_STEP)
            view.changed = False
            strips_done = 0
            last_change = now
        elif strips_done < STRIPS and now - last_change > 0.15:
            trace(gpu, view, STILL_SIZE, STILL_STEP, strips_done, STRIPS)
            strips_done += 1

        # 2. PAINT and 3. SHOW
        size = STILL_SIZE if strips_done == STRIPS else live_size
        paint(gpu, view, size)
        show(gpu, view, size, gpu.ctx.screen, glfw.get_framebuffer_size(window))
        glfw.swap_buffers(window)

        if view.save:
            save_picture(gpu, view, size)
            view.save = False

        title_frames += 1
        if now - title_time > 0.5:
            fps = title_frames / (now - title_time)
            title_time, title_frames = now, 0
            glfw.set_window_title(window, title(view, fps, size))
            # Too slow for 1.5 seconds? Then use a smaller live picture
            slow = slow + 1 if fps < 24 and not view.paused else 0
            if slow == 3 and view.auto_quality and view.quality > 0:
                view.quality -= 1
                slow = 0
                print(f"Running slowly, so I switched to "
                      f"{MOVING_SIZES[view.quality][1]}p. Keys 1, 2, 3 change it.")

        # Don't run faster than needed: saves battery and heat
        spare = 1 / MAX_FPS - (glfw.get_time() - now)
        if spare > 0:
            time.sleep(spare)

    if live_frames > 0:
        print(f"While live: {live_frames / live_time:.0f} fps on average "
              f"({live_frames} frames)")
    glfw.terminate()


if __name__ == "__main__":
    main()
