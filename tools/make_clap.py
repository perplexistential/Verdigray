#!/usr/bin/env python3
"""A dry hand clap, synthesised (so it is ours: CC0), for mray --impulse-response demos.

A clap is a few milliseconds of noise: the fingers' slap, then the palms 2-3 ms later.
The air trapped between cupped hands rings near 1-2 kHz. So: two noise bursts with a
fast attack and a ~6 ms decay, some of it through a resonance at 1.3 kHz. Mono,
48 kHz, 16-bit, 0.3 s. Standard library only.

    tools/make_clap.py OUT.wav [SEED]
"""
import math
import random
import struct
import sys
import wave

RATE = 48000


def resonator(x, f0, q):
    """RBJ band-pass (constant 0 dB peak) biquad."""
    w0 = 2 * math.pi * f0 / RATE
    al = math.sin(w0) / (2 * q)
    a0 = 1 + al
    b0, b2 = al / a0, -al / a0
    a1, a2 = -2 * math.cos(w0) / a0, (1 - al) / a0
    y, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
    for v in x:
        o = b0 * v + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, v, y1, o
        y.append(o)
    return y


def main():
    out = sys.argv[1]
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 58)
    n = int(0.3 * RATE)
    sig = [0.0] * n
    start = int(0.01 * RATE)        # 10 ms of silence first
    for delay_ms, amp, tau_ms in ((0.0, 0.45, 2.5), (2.6, 1.0, 6.0)):
        s0 = start + int(delay_ms * RATE / 1000)
        for i in range(s0, n):
            t = (i - s0) / RATE
            env = min(1.0, t / 0.0004) * math.exp(-t / (tau_ms / 1000))
            if t > 0.001 and env < 1e-5:
                break
            sig[i] += amp * env * rng.gauss(0, 1)
    ring = resonator(sig, 1300, 2.0)
    mix = [0.55 * a + 1.6 * b for a, b in zip(sig, ring)]
    peak = max(abs(v) for v in mix)
    pcm = [int(32767 * 0.89 * v / peak) for v in mix]   # -1 dBFS
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack("<%dh" % n, *pcm))


if __name__ == "__main__":
    main()
