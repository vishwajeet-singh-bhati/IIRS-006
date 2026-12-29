"""Compressed size after CCSDS 123, the standard for lossless compression of hyperspectral images on satellites.

Written from the standard (issue 1 of 2012, which issue 2 of 2019 contains as its lossless mode): adaptive linear prediction from the
bands before and the pixels around, then the sample-adaptive entropy coder. We count the bits instead of writing a file.
decode() turns the coded numbers back into the image, which shows that nothing is lost.
"""
import numpy as np
from numba import njit

BANDS_BEFORE, OMEGA, STEP, V_MIN, V_MAX = 3, 13, 64, -1, 3               # prediction bands, weight resolution, weight update speed
COUNT_START, COUNT_MAX, START, LONGEST = 1, 6, 3, 18                     # entropy coder


@njit(cache=True)
def _run(x, coded, depth, backwards):
    """x: (bands, lines, pixels). Forwards: fills `coded` from x. Backwards: fills x from `coded`. Returns the number of bits."""
    nz, ny, nx = x.shape
    s_max, s_mid, p_max = 2 ** depth - 1, 2 ** (depth - 1), BANDS_BEFORE
    central = np.zeros((p_max, ny, nx), np.int64)                        # how each pixel differs from its surroundings, for the last bands
    w_low, w_high, bits = -2 ** (OMEGA + 2), 2 ** (OMEGA + 2) - 1, 0
    for z in range(nz):
        w, u = np.zeros(3 + p_max, np.int64), np.zeros(3 + p_max, np.int64)
        first = 7 * 2 ** OMEGA // 8
        for i in range(p_max):
            w[3 + i] = first; first //= 8
        used = min(z, p_max)
        count, total = 2 ** COUNT_START, ((3 * 2 ** (START + 6) - 49) * 2 ** COUNT_START) >> 7
        for y in range(ny):
            for c in range(nx):
                t = y * nx + c
                if t == 0:
                    local, twice = 0, (2 * x[z - 1, 0, 0] if z else 2 * s_mid)
                else:
                    if y == 0:
                        local = 4 * x[z, 0, c - 1]
                    elif c == 0:
                        local = 2 * (x[z, y - 1, 0] + (x[z, y - 1, 1] if nx > 1 else x[z, y - 1, 0]))
                    elif c == nx - 1:
                        local = x[z, y, c - 1] + x[z, y - 1, c - 1] + 2 * x[z, y - 1, c]
                    else:
                        local = x[z, y, c - 1] + x[z, y - 1, c - 1] + x[z, y - 1, c] + x[z, y - 1, c + 1]
                    if y:
                        north = 4 * x[z, y - 1, c] - local
                        u[0], u[1], u[2] = north, (4 * x[z, y, c - 1] - local if c else north), (4 * x[z, y - 1, c - 1] - local if c else north)
                    else:
                        u[0] = u[1] = u[2] = 0
                    guess = 0
                    for i in range(3):
                        guess += w[i] * u[i]
                    for i in range(used):
                        u[3 + i] = central[(z - 1 - i) % p_max, y, c]
                        guess += w[3 + i] * u[3 + i]
                    twice = ((guess + 2 ** OMEGA * (local - 4 * s_mid)) >> (OMEGA + 1)) + 2 * s_mid + 1
                    twice = min(max(twice, 0), 2 * s_max + 1)
                p = twice >> 1
                room = min(p, s_max - p)
                if backwards:
                    m = coded[z, y, c]
                    if m > 2 * room:
                        e = m - room if room == p else room - m
                    elif m % 2 == 0:
                        e = m // 2 if twice % 2 == 0 else -(m // 2)
                    else:
                        e = -((m + 1) // 2) if twice % 2 == 0 else (m + 1) // 2
                    x[z, y, c] = p + e
                else:
                    e = x[z, y, c] - p
                    if abs(e) > room:
                        m = abs(e) + room
                    elif (e if twice % 2 == 0 else -e) >= 0:
                        m = 2 * abs(e)
                    else:
                        m = 2 * abs(e) - 1
                    coded[z, y, c] = m
                value = x[z, y, c]
                if t == 0:
                    bits += depth                                        # the first sample of a band is stored as it is
                else:
                    level, k = total + ((49 * count) >> 7), 0
                    if 2 * count <= level:
                        while k < depth - 2 and count << (k + 1) <= level:
                            k += 1
                    q = m >> k
                    bits += q + 1 + k if q < LONGEST else LONGEST + depth
                    if count < 2 ** COUNT_MAX - 1:
                        total += m; count += 1
                    else:
                        total = (total + m + 1) >> 1; count = (count + 1) >> 1
                    sign = 1 if 2 * value - twice >= 0 else -1
                    r = min(max(V_MIN + (t - nx) // STEP, V_MIN), V_MAX) + depth - OMEGA
                    for i in range(3 + used):
                        a = sign * u[i]
                        a = (a + (1 << r)) >> (r + 1) if r >= 0 else ((a << -r) + 1) >> 1
                        w[i] = min(max(w[i] + a, w_low), w_high)
                central[z % p_max, y, c] = 4 * value - local if t else 0
    return bits


def encode(image, depth=12):
    """image: whole numbers (lines, pixels, bands). Returns (bits, coded numbers)."""
    x = np.ascontiguousarray(np.moveaxis(image, -1, 0)).astype(np.int64)
    assert x.min() >= 0 and x.max() < 2 ** depth, "values do not fit into the given number of bits"
    coded = np.zeros(x.shape, np.int64)
    return _run(x, coded, depth, False) + 160, coded                     # 160 bits: header with size and settings


def decode(coded, depth=12):
    x = np.zeros(coded.shape, np.int64)
    _run(x, coded.copy(), depth, True)
    return np.moveaxis(x, 0, -1)
