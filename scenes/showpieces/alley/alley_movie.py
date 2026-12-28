#!/usr/bin/env python3
"""The alley movie (mrt-66): writes alley_movie.ray, the still's scene (make_alley.py) with
an animation block for movie.py.

    python3 alley_movie.py                    # XRES, N, RAIN as for make_alley.py
    python3 alley_movie.py --check            # where the event lands in frame, frame by frame
    ../../../movie.py alley_movie.ray --gpu   # (from the repo) renders it, all frames in one process

What happens, in 10 s at 24 fps:
  - the camera cranes down and pushes in, from head height to just above the puddle, and
    settles on the still's framing (make_alley.EYE / COI) at 9 s;
  - the steam rises through the grate and a slight breeze tears it toward the garage;
  - rain falls (each drop blurred over a 180-degree shutter);
  - a car passes along the street behind the camera; its headlights sweep the alley mouth
    and the driver flicks a cigarette out of the window. It flies over the camera's shoulder,
    hits the asphalt by the oil slick in a burst of sparks, hops once (a few more sparks),
    skids, and lies smouldering at the puddle's edge, its ember reflected in the water.
The cigarette and the sparks are simulated here and written as per-frame keyframe tracks;
their motion blur (motion_sphere / motion_transform over the shutter) is written here too,
so movie.py runs with its own shutter off.

Render time (XRES=3840 N=6, 36 spp, OIDN, an RTX 4070): 85 s a frame on the GPU, 5.7 h for
the 240 frames; the hero still (N=12) 285 s. The CPU (12 threads, adaptive up to 36 spp)
takes ~3x as long per pixel, an estimated ~6.5 min a frame, ~26 h for the film.
"""
import math, os, random, sys
import make_alley as M

FPS, DUR = 24, 10.0
FRAMES = int(round(FPS * DUR))
SHUTTER = 0.5                    # of a frame, as a film camera's 180-degree shutter
SH_DT = SHUTTER / FPS
G = 9.81

# ---------------------------------------------------------------- camera
CAM0_EYE, CAM0_COI = (0.05, 0.95, 2.4), (1.6, -0.6, -19.0)
CAM_T1 = 9.0                     # the move ends on the still's framing


def smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def camera(t):
    s = smooth(t / CAM_T1)                         # = movie.py's ease_in_out
    lerp = lambda a, b: tuple(x + (y - x) * s for x, y in zip(a, b))
    return lerp(CAM0_EYE, M.EYE), lerp(CAM0_COI, M.COI)


# ---------------------------------------------------------------- the car
CAR_V = 8.0                      # m/s along +x, on the street behind the camera
CAR_Z = 6.1                      # the car's middle; its left (driver's) side faces the alley
WIN = (1.1, 5.3)                 # the driver's window: height, z
T_FLICK, T_FLY = 3.85, 1.25      # the flick, and the flight to the ground (a high lob: it
                                 #  falls into frame from the top, readable for ~10 frames)
X_FLICK = -1.9                   # the window's x at the flick
CAR_T0 = T_FLICK - (X_FLICK + 14.0) / CAR_V     # the driver is at x = -14 then


def car_x(t):
    return -14.0 + CAR_V * (t - CAR_T0)


# ---------------------------------------------------------------- the cigarette
CIG_R, CIG_L = 0.0045, 0.09       # half-thickness and length (m)
FILTER = 0.024
EMBER_R = 0.0042


def wet(x, z):
    return M.ground_h(x, z, 0.02) < 0.0015


def gy(x, z):
    """The surface the cigarette and sparks land on: asphalt, or the water at y = 0."""
    return max(0.0, M.ground_h(x, z, 0.02))


def landing():
    """Where the cigarette comes to rest: dry asphalt at the puddle's edge, near the oil's
    left side, in frame at the end; and the impact point and the hop's landing before it,
    back along its flight, also dry (sparks need asphalt)."""
    best = None
    for i in range(-60, 20):
        for j in range(-40, 30):
            x, z = M.OIL_C[0] - 0.6 + i * 0.01, M.OIL_C[1] + j * 0.01
            if wet(x, z):
                continue
            near = any(wet(x + dx, z + dz) for dx, dz in ((0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)))
            if not near:
                continue
            h = (x - X_FLICK, z - WIN[1])
            n = math.hypot(*h)
            d = (h[0] / n, h[1] / n)
            p2 = (x - d[0] * 0.07, z - d[1] * 0.07)
            p1 = (x - d[0] * 0.31, z - d[1] * 0.31)
            if wet(*p1) or wet(*p2):
                continue
            uv = M.project((x, 0, z))
            if not uv or not (0.12 < uv[0] < 0.62 and 0.62 < uv[1] < 0.9):
                continue
            dist = math.hypot(x - (M.OIL_C[0] - M.OIL_R[0]), z - M.OIL_C[1])
            if best is None or dist < best[0]:
                best = (dist, (x, z), p2, p1, d)
    if best is None:
        sys.exit("alley_movie: no dry landing spot by the oil")
    return best[1:]


P3, P2, P1, DIR = landing()
T_HIT = T_FLICK + T_FLY
T_HOP = 0.21                      # the hop's flight
T_HIT2 = T_HIT + T_HOP
T_SKID = 0.3
T_REST = T_HIT2 + T_SKID
W0 = (X_FLICK, WIN[0], WIN[1])
Y1 = gy(*P1) + CIG_R
V0 = ((P1[0] - W0[0]) / T_FLY, (Y1 - W0[1] + 0.5 * G * T_FLY ** 2) / T_FLY, (P1[1] - W0[2]) / T_FLY)
SPIN1, SPIN2 = 2 * math.pi * 5.0, 2 * math.pi * 2.5     # end over end: in flight, in the hop
YAW_SKID = math.radians(38)


def cig_state(t):
    """(centre, tumble angle theta, yaw, ember brightness) or None before the flick."""
    if t < T_FLICK:
        return None
    if t < T_HIT:
        a = t - T_FLICK
        c = (W0[0] + V0[0] * a, W0[1] + V0[1] * a - 0.5 * G * a * a, W0[2] + V0[2] * a)
        th = 0.6 + SPIN1 * a
        fl = 1.1 + 0.15 * math.sin(a * 61) + 0.1 * math.sin(a * 37 + 1)
        return c, th, 0.0, fl
    th_hit = 0.6 + SPIN1 * T_FLY
    if t < T_HIT2:
        a = t - T_HIT
        s = a / T_HOP
        y2 = gy(*P2) + CIG_R
        vy = (y2 - Y1 + 0.5 * G * T_HOP ** 2) / T_HOP
        c = (P1[0] + (P2[0] - P1[0]) * s, Y1 + vy * a - 0.5 * G * a * a, P1[1] + (P2[1] - P1[1]) * s)
        flash = 2.6 * math.exp(-a / 0.05)
        return c, th_hit + SPIN2 * a, 0.0, 1.0 + flash
    th_hop = th_hit + SPIN2 * T_HOP
    th_rest = round(th_hop / math.pi) * math.pi
    y3 = gy(*P3) + CIG_R
    if t < T_REST:
        a = t - T_HIT2
        s = 1 - (1 - a / T_SKID) ** 2                 # decelerating
        y2 = gy(*P2) + CIG_R
        c = (P2[0] + (P3[0] - P2[0]) * s, y2 + (y3 - y2) * s, P2[1] + (P3[1] - P2[1]) * s)
        flash = 1.4 * math.exp(-a / 0.05)
        return c, th_hop + (th_rest - th_hop) * smooth(a / T_SKID), YAW_SKID * s, 0.95 + flash
    a = t - T_REST                                    # smouldering: it breathes
    e = 0.62 + 0.22 * math.sin(2 * math.pi * 0.45 * a + 0.5) + 0.05 * math.sin(a * 23)
    return (P3[0], y3, P3[1]), th_rest, YAW_SKID, e


def cig_frame(st):
    """The cigarette's axis a, its 4x4 transform (row major), the ember's centre."""
    c, th, yaw, _ = st
    h0 = (DIR[0], 0.0, DIR[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    h = (h0[0] * cy - h0[2] * sy, 0.0, h0[0] * sy + h0[2] * cy)
    up = (0.0, 1.0, 0.0)
    a = tuple(math.cos(th) * h[i] + math.sin(th) * up[i] for i in range(3))
    n = tuple(-math.sin(th) * h[i] + math.cos(th) * up[i] for i in range(3))
    b = M.cross(a, n)
    T = [a[0], n[0], b[0], c[0],
         a[1], n[1], b[1], c[1],
         a[2], n[2], b[2], c[2],
         0, 0, 0, 1]
    tip = CIG_L / 2 + EMBER_R * 0.4
    ember = tuple(c[i] + a[i] * tip for i in range(3))
    return T, ember


HIDDEN_T = [1, 0, 0, 0, 0, 1, 0, -3, 0, 0, 1, 0, 0, 0, 0, 1]   # under the street


# ---------------------------------------------------------------- the sparks
class Spark:
    def __init__(self, rnd, t0, p, d, power):
        self.t0, self.p = t0, p
        side = (-d[1], d[0])
        sh = rnd.uniform(1.0, 4.2) * power
        k = rnd.gauss(0, 0.65)
        hx, hz = d[0] + side[0] * k, d[1] + side[1] * k
        n = math.hypot(hx, hz)
        self.v = (hx / n * sh, rnd.uniform(0.8, 2.8) * power, hz / n * sh)
        self.life = rnd.uniform(0.35, 1.0) * (0.6 + 0.4 * power)
        self.bright = rnd.uniform(0.6, 1.4) * power
        self.ph = rnd.uniform(0, 6.3)
        self.track = self._simulate()

    def _simulate(self, dt=1 / 960):
        """Positions every dt over its life: falling, bouncing off the asphalt (twice, then
        skidding), and dying where it lands in water."""
        x, y, z = self.p
        vx, vy, vz = self.v
        out, bounces, end = [], 0, self.life
        tt = 0.0
        while tt <= self.life + 1e-9:
            out.append((x, y, z))
            vy -= G * dt
            x, y, z = x + vx * dt, y + vy * dt, z + vz * dt
            g = gy(x, z) + 0.002
            if y < g:
                if wet(x, z):                       # a hiss in the puddle
                    end = min(end, tt)
                    y = g
                    vx = vy = vz = 0.0
                else:
                    y = g
                    bounces += 1
                    if bounces <= 2:
                        vy, vx, vz = -vy * 0.32, vx * 0.55, vz * 0.55
                    else:
                        vy = 0.0
                        f = max(0.0, 1 - 6 * dt)
                        vx, vz = vx * f, vz * f
            tt += dt
        self.end = end
        return out

    def at(self, t):
        """(position, brightness) at time t, or None when not alive."""
        a = t - self.t0
        if a < 0 or a > self.end:
            return None
        i = min(len(self.track) - 1, int(a * 960))
        b = self.bright * (1 - a / self.life) ** 1.4 * (1 + 0.35 * math.sin(a * 95 + self.ph))
        return self.track[i], max(0.0, b)


def make_sparks():
    rnd = random.Random(7)
    sp = []
    p1 = (P1[0], gy(*P1) + 0.004, P1[1])
    p2 = (P2[0], gy(*P2) + 0.004, P2[1])
    for _ in range(34):
        sp.append(Spark(rnd, T_HIT + rnd.uniform(0, 0.03), p1, DIR, 1.0))
    for _ in range(10):
        sp.append(Spark(rnd, T_HIT2 + rnd.uniform(0, 0.02), p2, DIR, 0.55))
    return sp


SPARKS = make_sparks()


# ---------------------------------------------------------------- the movie's scene
def fmt(v):
    return " ".join("%.6g" % x for x in v)


class Movie:
    head = ("# scenes/showpieces/alley/alley_movie.ray: the rain-soaked alley (mrt-66), the movie: the camera\n"
            "#  cranes down to the puddle while a passing car's driver flicks a cigarette that sparks on the street\n"
            "# Written by scenes/showpieces/alley/alley_movie.py (edit that, not this). Needs make fetch-textures.\n"
            "# Render (from the repo):  ./movie.py scenes/showpieces/alley/alley_movie.ray --gpu\n")
    steam = ("0.42*t", "0.16*t")              # the noise rises, and a breeze carries it toward +x

    def rain(self, rnd, count):
        """The still's rain, falling: each drop cycles through 7 m of height, slanting with
        the breeze, blurred over the shutter (written here, not by movie.py: a drop that wraps
        to the top mid-shutter must not streak across the frame)."""
        vy, vx = 6.5, 0.35
        dy, dx = vy * SH_DT, vx * SH_DT
        k = vx / vy
        lines = ["    # rain: %d drops falling at %.1f m/s, cycling through 7 m; blurred over the shutter\n"
                 % (count, vy)]
        for _ in range(count):
            z = M.EYE[2] - 0.6 - 26 * rnd.random() ** 1.6
            x = rnd.uniform(M.LW + 0.05, M.RW - 0.05 - 7 * k)
            y0 = rnd.uniform(0.05, 7.05)
            r = rnd.uniform(0.0018, 0.003)
            ph = "((%.3f-%g*t)%%7)" % (y0, vy)
            px, py = "%.3f+%.5f*(7-%s)" % (x, k, ph), "0.05+%s" % ph
            lines.append(
                "    begin_sphere\n      position {%s} {%s} %.3f\n      radius %.4f\n"
                "      motion_sphere {%s+%.4f} {%s-%.4f} %.3f %.4f\n%s    end_sphere\n"
                % (px, py, z, r, px, dx, py, dy, z, r, M.RAIN))
        return "".join(lines)

    def extra(self):
        out = []
        # the car's lights: halogen headlights (spots pointing along the street, flared toward
        #  the alley as it passes) and red tail lights
        for dz in (-0.55, 0.65):
            out.append(
                "    # the passing car: a headlight\n    begin_light\n"
                "      position {car+1.95} 0.68 %.2f\n      radius 0.07\n      falloff 4\n"
                "      spot_direction 1 -0.05 -0.65\n      spot_angle 60\n      spot_falloff 25\n"
                "      spectrum blackbody 3400\n      color 14 14 14\n      shadow_samples 2\n    end_light\n"
                % (CAR_Z + dz))
            out.append(
                "    # the passing car: a tail light\n    begin_light\n"
                "      position {car-2.35} 0.82 %.2f\n      radius 0.05\n      falloff 2\n"
                "      color .5 .02 .01\n      shadow_samples 1\n    end_light\n" % (CAR_Z + dz))
        # the cigarette: paper and filter (square tubes; 8 mm across), and its ember
        for name, x0, x1, m in (("paper", -CIG_L / 2 + FILTER, CIG_L / 2, M.mat("color .82 .8 .74", "ambient 0 0 0", "phong 1", "specular .04")),
                                ("filter", -CIG_L / 2, -CIG_L / 2 + FILTER, M.mat("color .72 .42 .18", "ambient 0 0 0", "phong 1", "specular .05"))):
            r = CIG_R
            vs = [(x, y, z) for x in (x0, x1) for y in (-r, r) for z in (-r, r)]
            out.append("    # the cigarette's %s\n    begin_poly\n" % name)
            out += ["      vertex %.4f %.4f %.4f\n" % v for v in vs]
            out.append("      poly 0 1 3 2\n      poly 4 6 7 5\n      poly 0 4 5 1\n      poly 2 3 7 6\n"
                       "      poly 0 2 6 4\n      poly 1 5 7 3\n")
            out.append("      transform {cig}\n      motion_transform {cig2}\n%s    end_poly\n" % m)
        out.append(
            "    # the ember\n    begin_sphere\n      position {emb[0]} {emb[1]} {emb[2]}\n      radius %.4f\n"
            "      motion_sphere {emb[3]} {emb[4]} {emb[5]} %.4f\n"
            "%s    end_sphere\n" % (EMBER_R, EMBER_R,
                                    M.mat("color 0 0 0", "ambient 0 0 0", "phong 1", "specular 0",
                                          "emission {30*emb[6]} {8.5*emb[6]} {1.5*emb[6]}")))
        out.append(
            "    # the ember's light on the wet asphalt\n    begin_light\n"
            "      position {emb[0]} {emb[1]+0.004} {emb[2]}\n      radius 0.004\n      falloff 0.1\n"
            "      spectrum blackbody 1500\n      color {0.2*emb[6]+1e-6} {0.2*emb[6]+1e-6} {0.2*emb[6]+1e-6}\n"
            "      shadow_samples 1\n    end_light\n")
        for k in range(len(SPARKS)):
            out.append(
                "    # a spark\n    begin_sphere\n      position {s%d[0]} {s%d[1]} {s%d[2]}\n      radius 0.0032\n"
                "      motion_sphere {s%d[3]} {s%d[4]} {s%d[5]} 0.0032\n%s    end_sphere\n"
                % (k, k, k, k, k, k, M.mat("color 0 0 0", "ambient 0 0 0", "phong 1", "specular 0",
                                           "emission {70*s%d[6]} {26*s%d[6]} {5*s%d[6]}" % (k, k, k))))
        out.append(
            "    # the sparks' light on the street\n    begin_light\n"
            "      position %.3f %.3f %.3f\n      radius 0.02\n      falloff 0.3\n"
            "      spectrum blackbody 1900\n      color {spk+1e-6} {spk+1e-6} {spk+1e-6}\n"
            "      shadow_samples 2\n    end_light\n" % (P1[0], gy(*P1) + 0.06, P1[1]))
        return "".join(out)

    def anim(self):
        L = ["  begin_animation\n    duration %g\n    fps %d\n    seed 66\n" % (DUR, FPS)]

        def track(name, keys):
            L.append("    track %s\n" % name)
            L.extend("      key %.6f %s%s\n" % (t, fmt(v), (" " + e) if e else "") for t, v, e in keys)
            L.append("    end_track\n")
        e0, c0 = CAM0_EYE, CAM0_COI
        if os.environ.get("STATIC"):            # a flicker test: the end framing throughout
            e0, c0 = M.EYE, M.COI
        track("eye", [(0, e0, "ease_in_out"), (CAM_T1, M.EYE, "")])
        track("coi", [(0, c0, "ease_in_out"), (CAM_T1, M.COI, "")])
        track("focus", [(0, (3.4,), "ease_in_out"), (4.7, (3.2,), "ease_in_out"), (5.4, (2.5,), ""),
                        (7.6, (2.5,), "ease_in_out"), (9.4, (3.1,), "")])
        track("car", [(0, (car_x(0),), ""), (DUR, (car_x(DUR),), "")])
        cig, cig2, emb, spk = [], [], [], []
        sp_tracks = [[] for _ in SPARKS]
        for i in range(FRAMES):
            t = i / FPS
            s0, s1 = cig_state(t), cig_state(t + SH_DT)
            if s0 is None:
                cig.append((t, HIDDEN_T, ""))
                cig2.append((t, HIDDEN_T, ""))
                emb.append((t, (0, -3, 0, 0, -3, 0, 0), ""))
            else:
                T0, e0p = cig_frame(s0)
                T1, e1p = cig_frame(s1 if s1 is not None else s0)
                cig.append((t, T0, ""))
                cig2.append((t, T1, ""))
                emb.append((t, e0p + e1p + (s0[3],), ""))
            total = 0.0
            for k, s in enumerate(SPARKS):
                a, b = s.at(t), s.at(t + SH_DT)
                if a is None:
                    sp_tracks[k].append((t, (P1[0], -3, P1[1], P1[0], -3, P1[1], 0), ""))
                    continue
                pb = b[0] if b else a[0]
                sp_tracks[k].append((t, a[0] + pb + (a[1],), ""))
                total += a[1]
            flash = 0.0
            for th, f in ((T_HIT, 1.0), (T_HIT2, 0.5)):
                if t >= th:
                    flash += f * math.exp(-(t - th) / 0.06)
            spk.append((t, (0.05 * total + 0.6 * flash,), ""))
        track("cig", cig)
        track("cig2", cig2)
        track("emb", emb)
        track("spk", spk)
        for k, tr in enumerate(sp_tracks):
            track("s%d" % k, tr)
        L.append("  end_animation\n")
        return "".join(L)


def check():
    print("car_t0 %.2f  flick %.2f  hit %.2f  hop %.2f  rest %.2f" % (CAR_T0, T_FLICK, T_HIT, T_HIT2, T_REST))
    print("P1 %s  P2 %s  P3 %s  dir %s  v0 %s" % tuple(fmt(p) for p in (P1, P2, P3, DIR, V0)))
    for i in range(int(T_FLICK * FPS) - 1, int(T_REST * FPS) + 3):
        t = i / FPS
        st = cig_state(t)
        if st is None:
            continue
        eye, coi = camera(t)
        uv = M.project(st[0], eye, coi)
        print("frame %3d t %.3f  cig %s  -> %s" % (i, t, fmt(st[0]), "behind" if uv is None else "%.3f %.3f" % uv))
    eye, coi = camera(DUR)
    print("rest in the last frame:", "%.3f %.3f" % M.project((P3[0], 0, P3[1]), eye, coi))


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        sys.exit(0)
    xres = int(os.environ.get("XRES", 1280))
    n = int(os.environ.get("N", 8))
    rain = int(os.environ.get("RAIN", 1400))
    out = os.path.join(M.HERE, "alley_movie.ray")
    with open(out, "w") as f:
        f.write(M.scene(xres, n, rain, movie=Movie()))
    print("wrote", out, "(%d frames)" % FRAMES)
