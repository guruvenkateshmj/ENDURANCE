"""
MISSION: fly to a giant spinning ship in front of a black hole.

Run:  python mission.py
Keep this file in the same folder as black_hole_deep.py and kerr_black_hole.py.

  1  ARRIVAL    2  SPIN UP    3  ACCIDENT    4  DOCKING     ESC  quit

  SPIN UP:   up / down arrows change the spin
  DOCKING:   arrows   slide the shuttle     E / D   forward / backward
             S / F    roll left / right     SPACE   stop sliding
             ENTER    try again / next level

THE PHYSICS (all real):
  - Spinning makes "gravity":  g-force = spin^2 * radius
  - In space nothing slows you down. You must brake yourself.
  - Your thrusters turn with you, so slide first and roll last.
  - Your seat is not exactly on the roll axis, so fast rolling presses you
    into it. Too long above 4 g and you pass out.
MADE UP: the ship, and its size next to the black hole (a real ship would be
far too small to see). A real ship would break apart at 68 RPM.
"""

import time
from types import SimpleNamespace

import glfw
import matplotlib
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import black_hole_deep as bh

# ---------------- SETTINGS: play with these ----------------
SHIP_NAME = "WAYFARER"
SIZES = [(960, 540), (1280, 720), (1920, 1080)]
START_SIZE = 1              # which of the sizes above to start with

EARTH_G = 9.81              # m/s^2
FLOOR_RADIUS = 28.0         # metres from the spin axis to the cabin floor
PERSON = 1.8                # height in metres
WALK = 1.4                  # walking speed in m/s
NORMAL_RPM = 5.6
ACCIDENT_RPM = 68.0

LEVELS = [5.6, 20.0, 40.0, 68.0]   # docking gets harder
SLIDE_POWER = 1.0           # m/s^2
MAIN_POWER = 2.0            # m/s^2
ROLL_POWER = 0.6            # rad/s^2
SEAT_RADIUS = 1.5           # metres from the shuttle's roll axis to your seat

MAX_OFFSET = 0.8            # to dock: at most this far off-centre (metres)
MAX_SPEED = 1.5             # ... not faster than this (m/s)
MAX_SPIN_ERROR = 3.0        # ... and spinning almost the same (RPM)
# -----------------------------------------------------------


# ---------------- PART 1: THE PHYSICS ----------------

def rpm_to_rad(rpm):
    """Turns per minute -> radians per second."""
    return rpm * 2 * np.pi / 60


def g_force(rpm, radius, walking=0.0):
    """
    How heavy you feel in a spinning ship, in g.
    walking: speed along the floor. Plus = with the spin, minus = against it.
    """
    speed = rpm_to_rad(rpm) * radius + walking
    return speed**2 / radius / EARTH_G


def new_shuttle():
    return SimpleNamespace(
        place=np.array([9.0, -6.0]),    # sideways distance from the port (m)
        distance=70.0,                  # how far in front of the port (m)
        slide=np.array([0.0, 0.0]),     # sideways speed (m/s)
        closing=0.0,                    # speed towards the port (m/s)
        roll=0.0, roll_speed=0.0,       # radians, radians per second
        awake=1.0)                      # 1 = fine, 0 = passed out


def move_shuttle(shuttle, push, seconds):
    """
    One small step in time. push says which thrusters fire, from -1 to 1:
    push.right, push.up, push.forward, push.roll, and push.stop (True/False).
    """
    # The thrusters are bolted to the shuttle, so they turn along with it
    c, s = np.cos(shuttle.roll), np.sin(shuttle.roll)
    right, up = np.array([c, s]), np.array([-s, c])
    pushing = SLIDE_POWER * (push.right * right + push.up * up)
    if push.stop:
        speed = np.hypot(*shuttle.slide)
        if speed > 0:
            brake = min(SLIDE_POWER * seconds, speed)
            shuttle.slide = shuttle.slide * (1 - brake / speed)

    # Newton: the push changes the speed, the speed changes the place.
    # Nothing else does. There is no air to slow you down.
    shuttle.slide = shuttle.slide + pushing * seconds
    shuttle.place = shuttle.place + shuttle.slide * seconds
    shuttle.closing += MAIN_POWER * push.forward * seconds
    shuttle.distance -= shuttle.closing * seconds
    shuttle.roll_speed += ROLL_POWER * push.roll * seconds
    shuttle.roll += shuttle.roll_speed * seconds

    # Too many g for too long, and you pass out (a simple rule of thumb)
    g = seat_g(shuttle)
    if g > 4:
        shuttle.awake -= 0.022 * (g - 4) * seconds
    else:
        shuttle.awake += 0.05 * seconds
    shuttle.awake = float(np.clip(shuttle.awake, 0, 1))


def seat_g(shuttle):
    return shuttle.roll_speed**2 * SEAT_RADIUS / EARTH_G


def rpm_of(shuttle):
    return shuttle.roll_speed * 60 / (2 * np.pi)


def check_docking(shuttle, ship_rpm):
    """Called when you touch the port. Returns (did it work, why)."""
    offset = np.hypot(*shuttle.place)
    drift = np.hypot(*shuttle.slide)
    error = abs(rpm_of(shuttle) - ship_rpm)
    if offset > MAX_OFFSET:
        return False, f"MISSED THE PORT: {offset:.1f} m off-centre"
    if shuttle.closing > MAX_SPEED:
        return False, f"TOO FAST: {shuttle.closing:.1f} m/s, stay under {MAX_SPEED}"
    if drift > 0.5:
        return False, f"SLIDING SIDEWAYS at {drift:.1f} m/s"
    if error > MAX_SPIN_ERROR:
        return False, f"SPIN DOESN'T MATCH: {error:.0f} RPM apart"
    return True, "DOCKED!"


# ---------------- PART 2: DRAWING THE SHIP (GLSL) ----------------

SHIP = bh.SHARED + f"const float WARM = {bh.MOVIE_TEMPERATURE:.1f};" + """
uniform vec2 size;
uniform float zoom;
uniform vec2 look;
uniform float roll;
uniform mat3 to_ship;       // turns world directions into ship directions
uniform vec3 port_place;    // the docking port, seen from the camera (metres)
uniform float headlight;
uniform float damage;       // 1 after the accident
uniform float blast;        // brightness of the explosion
uniform float blink;
out vec4 color;

// We draw with distances. Each function answers: "how far is p from me?"
// Ship directions: z is the spin axis. The docking port is at z = 0 and the
// rest of the ship is behind it (negative z). Everything is in metres.

float rod(vec3 p, vec3 a, vec3 b, float radius) {
    vec3 along = b - a;
    float part = clamp(dot(p - a, along) / dot(along, along), 0.0, 1.0);
    return length(p - a - part * along) - radius;
}

float can(vec3 p, float back, float front, float radius) {
    vec2 d = vec2(length(p.xy) - radius,
                  abs(p.z - 0.5 * (back + front)) - 0.5 * (front - back));
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float box(vec3 p, vec3 half_size) {
    vec3 q = abs(p) - half_size;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// Repeats something 3 times around the axis
vec3 three_times(vec3 p) {
    float third = 2.0 * PI / 3.0;
    float angle = mod(atan(p.y, p.x) + 0.5 * third, third) - 0.5 * third;
    return vec3(length(p.xy) * vec2(cos(angle), sin(angle)), p.z);
}

void closer(inout vec2 best, float d, float part) {
    if (d < best.x) best = vec2(d, part);
}

// Distance to the ship, and which part is closest: 1 hull, 2 cabins,
// 3 fuel tanks, 4 radiators, 5 engines, 6 docking port, 7 frame
vec2 ship(vec3 p) {
    vec2 best = vec2(1.0e6, 0.0);
    vec3 m = vec3(abs(p.x), p.yz);              // left and right are the same

    // Docking port: a short tube with a hole in it
    closer(best, max(can(p, -2.2, 0.0, 1.7), -can(p, -1.0, 1.0, 1.0)), 6.0);
    // Nose and hub
    float cone = length(p.xy) - (4.2 - 2.3 * (p.z + 9.0) / 6.8);
    closer(best, 0.9 * max(cone, abs(p.z + 5.6) - 3.4), 1.0);
    closer(best, can(p, -20.0, -9.0, 4.2) - 0.3, 1.0);

    // Two long arms with a crew cabin at each end
    closer(best, rod(m, vec3(3.0, 0.0, -12.0), vec3(23.0, 0.0, -12.0), 0.8), 1.0);
    closer(best, rod(m, vec3(1.5, 0.0, -34.0), vec3(23.5, 0.0, -13.5), 0.14), 7.0);
    closer(best, rod(vec3(m.x, abs(m.y), m.z), vec3(3.5, 1.5, -12.0),
                     vec3(23.5, 5.0, -12.0), 0.12), 7.0);
    float cabin = rod(m, vec3(25.5, -6.0, -12.0), vec3(25.5, 6.0, -12.0), 3.0);
    if (damage > 0.5 && p.x > 0.0) {            // the accident tore a hole
        cabin = max(cabin, 3.6 - length(p - vec3(27.6, 3.0, -10.4)));
        cabin = max(cabin, 2.2 - length(p - vec3(26.0, 7.6, -11.0)));
    }
    closer(best, cabin, 2.0);

    // The long frame: four beams, with a square rib every 4 metres
    vec2 q = abs(p.xy);
    float beams = length(q - 1.5) - 0.16;
    float rib = length(vec2(max(q.x, q.y) - 1.5, mod(p.z, 4.0) - 2.0)) - 0.12;
    closer(best, max(min(beams, 0.8 * rib), abs(p.z + 52.0) - 33.0), 7.0);
    closer(best, can(p, -85.0, -19.0, 0.6), 7.0);

    // Fuel tanks: two groups of three
    vec3 t = three_times(p);
    closer(best, length(vec3(t.x - 5.5, t.y, abs(p.z + 46.0) - 5.0)) - 4.4, 3.0);

    // Radiators: big thin plates that get rid of heat
    closer(best, box(vec3(p.x, abs(p.y) - 12.5, p.z + 69.0), vec3(0.12, 9.5, 6.5)), 4.0);

    // Engines
    closer(best, can(p, -90.0, -84.0, 3.4) - 0.2, 1.0);
    vec3 e = t - vec3(2.0, 0.0, 0.0);
    float bell = length(e.xy) - (0.7 - 0.22 * (p.z + 90.0));
    closer(best, 0.85 * max(abs(bell) - 0.06, abs(p.z + 92.6) - 2.6), 5.0);
    return best;
}

vec3 ship_light(vec3 p, float part, vec3 to_camera, vec3 to_hole, float far) {
    // The surface faces the way in which the distance grows fastest
    vec2 e = vec2(0.02, 0.0);
    vec3 normal = normalize(vec3(ship(p + e.xyy).x - ship(p - e.xyy).x,
                                 ship(p + e.yxy).x - ship(p - e.yxy).x,
                                 ship(p + e.yyx).x - ship(p - e.yyx).x) + 1.0e-6);
    vec3 paint = part == 2.0 ? vec3(0.66, 0.66, 0.64)
               : part == 3.0 ? vec3(0.62, 0.43, 0.18)
               : part == 4.0 ? vec3(0.09, 0.09, 0.11)
               : part == 5.0 ? vec3(0.17, 0.16, 0.16)
               : part == 6.0 ? vec3(0.45, 0.46, 0.48)
               : part == 7.0 ? vec3(0.30, 0.31, 0.33) : vec3(0.52, 0.53, 0.54);
    // Thin dark lines between the metal plates
    float around = atan(p.y, p.x) / PI * 8.0;
    float gap = part == 2.0 ? min(abs(fract(p.y / 2.0) - 0.5), abs(fract(p.z / 2.0) - 0.5))
                            : min(abs(fract(p.z / 2.5) - 0.5), abs(fract(around) - 0.5));
    if (part != 7.0) paint *= 0.62 + 0.38 * smoothstep(0.0, 0.035, gap);

    // Light from the disk: warm, and wide enough to reach around corners
    float facing = dot(normal, to_hole);
    float lit = pow(clamp((facing + 0.3) / 1.3, 0.0, 1.0), 1.4);
    float edge = pow(1.0 - max(dot(normal, to_camera), 0.0), 3.0)
                 * clamp(0.7 + facing, 0.0, 1.0);
    // Corners and gaps are darker: is there more ship right next to us?
    float open = clamp(ship(p + 1.2 * normal).x / 1.2, 0.0, 1.0);
    vec3 warm = glow(WARM) / glow(WARM).g;
    vec3 light = paint * (0.25 + 0.75 * open)
                 * (1.0 * lit * warm + 0.8 * edge * warm + vec3(0.045, 0.06, 0.085));
    // The shuttle's headlight
    light += paint * headlight * max(dot(normal, to_camera), 0.0)
             * vec3(1.0, 0.97, 0.9) / (1.0 + far * far / 1600.0);

    // Lamps on board
    if (part == 2.0 && abs(abs(p.x) - 25.6) < 0.42 && fract(p.y / 1.5) < 0.6
        && abs(p.y) < 7.0 && !(damage > 0.5 && p.x > 0.0))
        light += vec3(2.2, 1.6, 0.85);                              // windows
    if (part == 2.0 && damage > 0.5 && p.x > 0.0) {
        float torn = min(abs(length(p - vec3(27.6, 3.0, -10.4)) - 3.6),
                         abs(length(p - vec3(26.0, 7.6, -11.0)) - 2.2));
        light += vec3(5.0, 1.1, 0.15) * exp(-3.0 * torn);           // hot edges
    }
    if (part == 6.0) {
        float r = length(p.xy);
        if (normal.z > 0.7 && abs(r - 1.35) < 0.13 && fract(around) < 0.6)
            light += vec3(0.4, 3.0, 1.2);                           // green ring
        if (r < 0.95 && p.z < -0.8 && min(abs(p.x), abs(p.y)) < 0.07)
            light += vec3(2.5, 2.4, 2.2);                           // aiming cross
    }
    if (part == 4.0) light += vec3(0.16, 0.03, 0.005) * smoothstep(8.0, 0.0, abs(p.y) - 3.0);
    if (part == 1.0 && abs(p.z + 9.0) < 0.35 && abs(p.y) < 0.6)
        light += (p.x > 0.0 ? vec3(0.4, 5.0, 0.6) : vec3(6.0, 0.4, 0.2)) * blink;
    return light;
}

void main() {
    // Which way does this pixel look? The same steps as for the black hole:
    // x is right, y is up, z is forward, towards the hole.
    vec2 s = 2.0 * gl_FragCoord.xy / size - 1.0;
    vec3 d = normalize(vec3(s.x * zoom, s.y * zoom * size.y / size.x, 1.0));
    d.xy = vec2(cos(roll) * d.x - sin(roll) * d.y, sin(roll) * d.x + cos(roll) * d.y);
    d = vec3(d.x, cos(look.y) * d.y + sin(look.y) * d.z,
                  cos(look.y) * d.z - sin(look.y) * d.y);
    d = vec3(cos(look.x) * d.x + sin(look.x) * d.z, d.y,
             cos(look.x) * d.z - sin(look.x) * d.x);

    // From here on we use the ship's own directions
    vec3 from = to_ship * -port_place;
    d = to_ship * d;
    vec3 to_hole = to_ship * vec3(0.0, 0.0, 1.0);

    color = vec4(0.0);
    if (blast > 0.0) {                          // the explosion: a ball of light
        vec3 there = vec3(27.5, 3.0, -10.5) - from;
        float miss = length(there - max(dot(there, d), 0.0) * d);
        color = vec4(vec3(9.0, 4.0, 1.5) * blast, min(exp(-miss / 9.0) * blast, 1.0));
    }

    // Skip the ship if this pixel looks past it
    vec3 middle = vec3(0.0, 0.0, -46.0) - from;
    float nearest = dot(middle, d);
    float miss2 = dot(middle, middle) - nearest * nearest;
    const float REACH = 56.0;
    if (miss2 > REACH * REACH) return;
    float around = sqrt(REACH * REACH - miss2);
    float t = max(nearest - around, 0.05);
    float end = nearest + around;
    if (end < 0.0) return;

    // Walk along the line of sight. "How far is the ship?" is always a safe
    // step. We remember the closest call, to draw soft edges.
    float pixel = 2.0 * zoom / size.x;
    float best_gap = 1.0e6, best_t = t;
    for (int i = 0; i < 130 && t < end; i++) {
        float far = ship(from + t * d).x;
        float gap = far / (pixel * t);          // measured in pixels
        if (gap < best_gap) { best_gap = gap; best_t = t; }
        if (gap < 0.25) break;
        t += far;
    }
    float cover = clamp(1.25 - best_gap, 0.0, 1.0);
    if (cover <= 0.0) return;
    vec3 p = from + best_t * d;
    vec3 light = ship_light(p, ship(p).y, -d, to_hole, best_t);
    light = mix(light, light + color.rgb, color.a);
    color = vec4(light, max(cover, color.a));
}
"""

OVERLAY = """
#version 330 core
uniform sampler2D panel;    // the text and gauges
uniform vec4 area;
uniform float faint;        // 1 = you are passing out
uniform float alarm;
out vec4 color;
void main() {
    vec2 where = (gl_FragCoord.xy - area.xy) / area.zw;
    if (where.x < 0.0 || where.x > 1.0 || where.y < 0.0 || where.y > 1.0) discard;
    float r = length((where - 0.5) * vec2(1.78, 1.0));
    // Tunnel vision: darkness closes in from the sides
    float dark = smoothstep(1.05 - 1.05 * faint, 1.35 - 1.0 * faint, r) * step(0.01, faint);
    float red = alarm * smoothstep(0.45, 1.0, r);
    vec4 text = texture(panel, vec2(where.x, 1.0 - where.y));
    // Put the text over the darkness and the red alarm light
    float under = max(dark, 0.35 * red);
    vec3 under_color = vec3(0.7, 0.05, 0.02) * (1.0 - dark);
    float a = text.a + under * (1.0 - text.a);
    color = vec4((text.rgb * text.a + under_color * under * (1.0 - text.a))
                 / max(a, 0.001), a);
}
"""


# ---------------- PART 3: TEXT AND GAUGES ----------------

W, H = 1280, 720
WHITE, GREY = (235, 238, 242, 255), (150, 158, 170, 255)
GREEN, AMBER, RED = (90, 235, 140, 255), (255, 185, 70, 255), (255, 85, 70, 255)
FONT_FILE = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"
FONTS = {n: ImageFont.truetype(FONT_FILE, n) for n in (16, 20, 30, 44)}


def put(draw, x, y, text, size=20, color=WHITE, anchor="la"):
    draw.text((x + 1, y + 1), text, font=FONTS[size], fill=(0, 0, 0, 200), anchor=anchor)
    draw.text((x, y), text, font=FONTS[size], fill=color, anchor=anchor)


def bar(draw, x, y, width, part, color, label):
    put(draw, x, y - 24, label, 16, GREY)
    draw.rectangle((x, y, x + width, y + 12), outline=GREY, fill=(0, 0, 0, 110))
    filled = width * float(np.clip(part, 0, 1))
    if filled > 1:
        draw.rectangle((x, y, x + filled, y + 12), fill=color)


def traffic_light(value, good, okay):
    return GREEN if value <= good else AMBER if value <= okay else RED


def draw_panel(m):
    """Draws all the text for this moment as a see-through picture."""
    image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    put(draw, 24, H - 34 if m.scene == 4 else 20, "1 arrival   2 spin up   3 accident   4 docking   esc quit",
        16, GREY)

    if m.scene == 1:
        put(draw, W // 2, 632, f"The {SHIP_NAME}", 30, anchor="ma")
        put(draw, W // 2, 674, "Not spinning yet, so everyone on board floats.   "
            "Press 2 to spin it up.", 20, GREY, "ma")

    if m.scene in (2, 3):
        feet = g_force(m.rpm, FLOOR_RADIUS)
        color = traffic_light(abs(feet - 1), 0.1, 0.5) if feet < 3 else RED
        put(draw, 40, 110, f"{m.rpm:.1f} RPM", 44)
        put(draw, 40, 166, f"{feet:.2f} g at your feet", 30, color)
        rows = [("at your head", g_force(m.rpm, FLOOR_RADIUS - PERSON)),
                ("walking with the spin", g_force(m.rpm, FLOOR_RADIUS, WALK)),
                ("walking against it", g_force(m.rpm, FLOOR_RADIUS, -WALK)),
                ("in the middle", 0.0)]
        for i, (name, value) in enumerate(rows):
            put(draw, 40, 216 + 28 * i, f"{value:6.2f} g   {name}", 20, GREY)
    if m.scene == 2:
        put(draw, W // 2, 650, "Up / down arrows change the spin.   "
            "Can you find exactly 1 g?", 20, GREY, "ma")
    if m.scene == 3:
        if m.time > 3:
            put(draw, W // 2, 40, "EXPLOSION IN CABIN 2", 30, RED, "ma")
        if m.time > 9:
            times = (m.rpm / NORMAL_RPM)**2
            put(draw, W // 2, 632, f"{m.rpm / NORMAL_RPM:.0f}x the spin gives "
                f"{times:.0f}x the force.", 30, anchor="ma")
            put(draw, W // 2, 674, "Someone has to dock and stop it.   Press 4.",
                20, GREY, "ma")

    if m.scene == 4:
        draw_docking(draw, m)
    return image


def draw_docking(draw, m):
    s = m.shuttle
    offset, drift = np.hypot(*s.place), np.hypot(*s.slide)
    error = m.rpm - rpm_of(s)

    put(draw, 24, 24, f"LEVEL {m.level + 1} of {len(LEVELS)}: {LEVELS[m.level]:.0f} RPM", 20)
    put(draw, 24, 66, f"{max(s.distance, 0):.1f} m", 44)
    put(draw, 24, 122, f"{s.closing:+.2f} m/s", 30, traffic_light(s.closing, MAX_SPEED, 4))
    put(draw, 24, 158, f"touch the port below {MAX_SPEED} m/s", 16, GREY)
    put(draw, 24, 200, f"{offset:.1f} m off-centre", 20, traffic_light(offset, MAX_OFFSET, 3))
    put(draw, 24, 228, f"{drift:.2f} m/s sideways", 20, traffic_light(drift, 0.3, 0.5))

    # Spin: yours next to the ship's
    x = W - 284
    put(draw, x, 24, f"{abs(error):.1f} RPM apart", 30,
        traffic_light(abs(error), MAX_SPIN_ERROR, 10))
    most = max(LEVELS[m.level], 10) * 1.25
    bar(draw, x, 92, 260, m.rpm / most, AMBER, f"ship's spin  {m.rpm:.1f} RPM")
    bar(draw, x, 144, 260, rpm_of(s) / most,
        traffic_light(abs(error), MAX_SPIN_ERROR, 10), f"your spin  {rpm_of(s):.1f} RPM")
    g = seat_g(s)
    bar(draw, x, 196, 260, g / 10, traffic_light(g, 4, 6), f"your body feels  {g:.1f} g")
    bar(draw, x, 248, 260, s.awake, traffic_light(1 - s.awake, 0.3, 0.6), "awake")

    # Aiming circle: the dot shows where the port is, as seen from your seat
    cx, cy, scale = W // 2, H - 110, 6.0
    draw.ellipse((cx - 62, cy - 62, cx + 62, cy + 62), outline=GREY, fill=(0, 0, 0, 90))
    ring = MAX_OFFSET * scale + 5
    draw.ellipse((cx - ring, cy - ring, cx + ring, cy + ring), outline=GREEN)
    c, sn = np.cos(s.roll), np.sin(s.roll)
    px, py = -s.place
    dot = np.array([c * px + sn * py, -sn * px + c * py]) * scale
    length = np.hypot(*dot)
    if length > 56:
        dot *= 56 / length
    draw.ellipse((cx + dot[0] - 5, cy - dot[1] - 5, cx + dot[0] + 5, cy - dot[1] + 5),
                 fill=traffic_light(offset, MAX_OFFSET, 3))

    put(draw, W - 24, H - 84, "arrows slide   space stops sliding", 16, GREY, "ra")
    put(draw, W - 24, H - 60, "E forward   D backward", 16, GREY, "ra")
    put(draw, W - 24, H - 36, "S roll left   F roll right", 16, GREY, "ra")

    if m.state == "flying" and m.time < 9:
        put(draw, W // 2, 150, "Slide until the dot is in the green ring.", 20, anchor="ma")
        put(draw, W // 2, 178, "Then match the spin, and creep in slowly.", 20, anchor="ma")
    if m.state == "failed":
        put(draw, W // 2, 250, m.message, 30, RED, "ma")
        put(draw, W // 2, 296, "ENTER to try again", 20, anchor="ma")
    if m.state == "docked":
        put(draw, W // 2, 220, "DOCKED!", 44, GREEN, "ma")
        if m.rpm > NORMAL_RPM + 0.1:
            put(draw, W // 2, 280, "Firing thrusters to slow the spin...", 20, anchor="ma")
        elif m.level + 1 < len(LEVELS):
            put(draw, W // 2, 280, f"The {SHIP_NAME} is safe.   ENTER for "
                f"{LEVELS[m.level + 1]:.0f} RPM", 20, anchor="ma")
        else:
            put(draw, W // 2, 280, f"You saved the {SHIP_NAME}. That was the hardest "
                "one there is.", 20, anchor="ma")


# ---------------- PART 4: THE STORY ----------------

def new_mission():
    m = SimpleNamespace(scene=1, time=0.0, rpm=0.0, angle=0.0, level=0,
                        shuttle=new_shuttle(), state="flying", message="",
                        docked_roll=0.0, held=set(), auto=None)
    m.view = bh.starting_view()
    m.view.ship = m.view.star = False           # no small ship or planet here
    m.view.quality = START_SIZE
    return m


def go_to_scene(m, scene):
    m.scene, m.time = scene, 0.0
    if scene == 1:
        m.rpm = 0.0
    if scene == 2:
        m.rpm, m.target_rpm = 0.0, NORMAL_RPM
    if scene == 3:
        m.rpm = NORMAL_RPM
    if scene == 4:
        start_docking(m)


def start_docking(m):
    m.time = 0.0
    m.rpm = LEVELS[m.level]
    m.shuttle = new_shuttle()
    m.state, m.message = "flying", ""


def thrusters(m):
    """Which keys are held down right now?"""
    def key(name):
        return name in m.held
    return SimpleNamespace(
        right=key("right") - key("left"), up=key("up") - key("down"),
        forward=key("e") - key("d"),
        roll=key("s") - key("f"),              # left = counter-clockwise
        stop=key("space"))


def step(m, seconds):
    """Let a little time pass."""
    m.time += seconds
    if m.scene == 2:
        m.target_rpm += 1.2 * (("up" in m.held) - ("down" in m.held)) * seconds
        m.target_rpm = float(np.clip(m.target_rpm, 0, 12))
        m.rpm += np.clip(m.target_rpm - m.rpm, -1.2 * seconds, 1.2 * seconds)
    if m.scene == 3 and m.time > 3:
        m.rpm = min(m.rpm + 11 * seconds, ACCIDENT_RPM)

    if m.scene == 4 and m.state == "flying":
        # Many tiny steps are more accurate than one big one
        for i in range(8):
            move_shuttle(m.shuttle, (m.auto or thrusters)(m), seconds / 8)
            if m.shuttle.awake <= 0:
                m.state, m.message = "failed", "YOU PASSED OUT"
                break
            if m.shuttle.distance <= 0:
                worked, m.message = check_docking(m.shuttle, m.rpm)
                m.state = "docked" if worked else "failed"
                m.docked_roll = m.shuttle.roll - m.angle
                break
        if m.shuttle.distance > 400:
            m.state, m.message = "failed", "LOST IN SPACE"

    if m.state == "docked" and m.scene == 4:
        # Locked together: both slow down as one
        m.rpm = max(m.rpm - 5 * seconds, min(NORMAL_RPM, m.rpm))
        m.shuttle.roll_speed = rpm_to_rad(m.rpm)
        m.shuttle.awake = min(m.shuttle.awake + 0.1 * seconds, 1.0)
    m.angle += rpm_to_rad(m.rpm) * seconds
    if m.state == "docked" and m.scene == 4:
        m.shuttle.roll = m.angle + m.docked_roll
    bh.move_time(m.view, seconds)


def place_camera(m):
    """
    Where is the ship, and where do we look? x is right, y is up, z is forward
    (towards the black hole). The camera is always at (0, 0, 0).
    Returns the port's place and the direction the port points in.
    """
    v = m.view
    v.roll = v.look_x = v.look_y = 0.0
    if m.scene == 1:                            # gliding past, seen from the side
        x = -62 + 2.6 * min(m.time, 40)
        v.look_x = 0.0016 * (x + 40)
        return np.array([x + 40, -5.0, 112.0]), np.array([0.86, 0.10, -0.50])
    if m.scene in (2, 3):                       # looking at the spinning arms
        shake = 0.0
        if m.scene == 3 and m.time > 3:
            shake = 0.006 * np.exp(-(m.time - 3) / 1.5) + 0.0006
        v.look_x = 0.05 + shake * np.sin(61 * m.time)
        v.look_y = 0.03 + shake * np.sin(47 * m.time)
        return np.array([1.0, 1.0, 74.0]), np.array([-0.42, 0.22, -0.88])
    s = m.shuttle                               # from the pilot's seat
    v.roll = s.roll
    eye = max(s.distance, 0) + 2.0              # you sit 2 m behind the nose
    return np.array([-s.place[0], -s.place[1], eye]), np.array([0.0, 0.0, -1.0])


def ship_directions(axis, angle):
    """The ship's own x, y and z directions, turned by the spin angle."""
    z = axis / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    if np.linalg.norm(x) < 0.3:
        x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x /= np.linalg.norm(x)
    y = np.cross(x, z)                          # y is up when z points at you
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * x + s * y, -s * x + c * y, z])


# ---------------- PART 5: PUTTING IT ON THE SCREEN ----------------

def set_up(ctx):
    gpu = bh.set_up_graphics(ctx)
    gpu.ship = ctx.program(bh.COVER_EVERYTHING, SHIP)
    gpu.ship_all = ctx.vertex_array(gpu.ship, [])
    gpu.overlay = ctx.program(bh.COVER_EVERYTHING, OVERLAY)
    gpu.overlay_all = ctx.vertex_array(gpu.overlay, [])
    gpu.panel = bh.make_texture(ctx, (W, H), 4, "f1", True)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    return gpu


def draw_everything(gpu, m, size, screen, screen_size):
    v = m.view
    port, axis = place_camera(m)
    v.frame += 1

    # 1. The black hole, exactly as in black_hole_deep.py
    bh.trace(gpu, v, size, bh.MOVING_STEP)
    bh.paint(gpu, v, size)

    # 2. The ship on top of it
    target = bh.get_target(gpu, size)
    blast = 0.0
    if m.scene == 3 and m.time > 3:
        blast = 1.6 * np.exp(-(m.time - 3) / 0.7)
    directions = ship_directions(axis, m.angle)
    bh.set_values(gpu.ship, size=size, zoom=bh.lens_zoom(v),
                  look=(v.look_x, v.look_y), roll=v.roll % (2 * np.pi),
                  to_ship=tuple(directions.T.flatten()), port_place=tuple(port),
                  headlight=1.6 if m.scene == 4 else 0.0,
                  damage=float(m.scene == 3 and m.time > 3
                               or m.scene == 4 and m.level > 0),
                  blast=blast if blast > 0.01 else 0.0,
                  blink=1.0 if time.time() % 1.4 < 0.15 else 0.05)
    target.paint_buffer.use()
    gpu.ctx.enable(moderngl.BLEND)
    gpu.ship_all.render(moderngl.TRIANGLES, vertices=3)
    gpu.ctx.disable(moderngl.BLEND)
    target.picture.build_mipmaps()

    # 3. Glow and film look. Cinema bars only while the story plays
    bh.MOVIE_SHAPE = 16 / 9 if m.scene == 4 else 2.39
    bh.show(gpu, v, size, screen, screen_size)

    # 4. Text and gauges
    if v.frame % 3 == 1:
        gpu.panel.write(draw_panel(m).tobytes())
    w, h = screen_size
    scale = min(w / size[0], h / size[1])
    pic_w, pic_h = int(size[0] * scale), int(size[1] * scale)
    screen.use()
    screen.viewport = (0, 0, w, h)
    alarm = 0.0
    if m.scene == 3 and m.time > 3 or m.state == "failed" and m.scene == 4:
        alarm = 0.5 + 0.5 * np.sin(6 * m.time)
    faint = 1 - m.shuttle.awake if m.scene == 4 else 0.0
    gpu.panel.use(0)
    bh.set_values(gpu.overlay, panel=0, faint=faint, alarm=alarm,
                  area=((w - pic_w) // 2, (h - pic_h) // 2, pic_w, pic_h))
    gpu.ctx.enable(moderngl.BLEND)
    gpu.overlay_all.render(moderngl.TRIANGLES, vertices=3)
    gpu.ctx.disable(moderngl.BLEND)


ARROWS = {glfw.KEY_UP: "up", glfw.KEY_DOWN: "down", glfw.KEY_LEFT: "left",
          glfw.KEY_RIGHT: "right", glfw.KEY_SPACE: "space"}


def connect_keys(window, m):
    names = {}                                  # remembers the name of each key

    def on_key(window, key, code, action, mods):
        name = names.get(key) or ARROWS.get(key) or glfw.get_key_name(key, code) or ""
        names[key] = name
        if action == glfw.RELEASE:
            m.held.discard(name)
        if action != glfw.PRESS:
            return
        m.held.add(name)
        scenes = {glfw.KEY_1: 1, glfw.KEY_2: 2, glfw.KEY_3: 3, glfw.KEY_4: 4}
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key in scenes:
            go_to_scene(m, scenes[key])
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER) and m.scene == 4:
            if m.state == "docked" and m.level + 1 < len(LEVELS):
                m.level += 1
            if m.state != "flying":
                start_docking(m)

    glfw.set_key_callback(window, on_key)


def main():
    window = bh.open_window()
    glfw.set_window_title(window, "Mission")
    print("Making the clouds and the sky...")
    gpu = set_up(moderngl.create_context(require=330))
    print("Graphics chip:", gpu.ctx.info["GL_RENDERER"])
    m = new_mission()
    connect_keys(window, m)

    last = check_time = glfw.get_time()
    frames = all_frames = slow = 0
    start = last
    while not glfw.window_should_close(window):
        now = glfw.get_time()
        seconds = min(now - last, 0.1)
        last = now
        glfw.poll_events()
        step(m, seconds)
        draw_everything(gpu, m, SIZES[m.view.quality], gpu.ctx.screen,
                        glfw.get_framebuffer_size(window))
        glfw.swap_buffers(window)

        # Too slow for a while? Then draw a smaller picture
        frames += 1
        all_frames += 1
        if now - check_time > 0.5:
            fps = frames / (now - check_time)
            glfw.set_window_title(window, f"Mission | {fps:.0f} fps, "
                                  f"{SIZES[m.view.quality][1]}p")
            slow = slow + 1 if fps < 28 else 0
            if slow == 3 and m.view.quality > 0:
                m.view.quality -= 1
                slow = 0
            check_time, frames = now, 0
        spare = 1 / bh.MAX_FPS - (glfw.get_time() - now)
        if spare > 0:
            time.sleep(spare)

    print(f"{all_frames / (glfw.get_time() - start):.0f} fps on average")
    glfw.terminate()


if __name__ == "__main__":
    main()
