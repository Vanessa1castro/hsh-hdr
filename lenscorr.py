"""Lens corrections from the Lensfun database (lenses.json, built from lensfun.github.io, CC BY-SA 3.0).

For each photo the camera and lens are read from the RAW (raw_io.read_info), the matching lens
profile is found, its numbers are blended for the photo's focal length and aperture, and three
fixes are applied, the same ones as Lightroom/Camera Raw "Lens corrections":

  * vignetting  (dark corners)          - on the linear RAW data, before the HDR merge
  * distortion  (curved straight lines) - geometric, after the merge (where _lens used to run)
  * chromatic aberration (colour edges) - red and blue are scaled slightly, in the same step

Formulas and coordinate systems follow Lensfun (libs/lensfun/modifier.cpp):
  distortion/TCA ("Hugin" models): r = 1 is half the SHORT side of the calibration sensor
  vignetting ("pa" model):         r = 1 is the corner of the calibration sensor
A profile measured on a different sensor size (crop factor / aspect) is rescaled.
"""
import json
import math
import os
import re

import cv2
import numpy as np

_DB = None
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lenses.json')
_FF_DIAG = math.hypot(36.0, 24.0)


def _db():
    global _DB
    if _DB is None:
        try:
            with open(_DB_PATH) as fh:
                _DB = json.load(fh)
        except (OSError, ValueError) as e:
            print(f'[lens] database not available: {e}')
            _DB = {'cameras': [], 'lenses': []}
    return _DB


def _norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', (s or '').lower()).strip()


def _tokens(s):
    return set(_norm(s).split())


def _nums(s):
    """Numbers in a lens name ('14-24mm F2.8' -> {'14', '24', '2.8'})."""
    return set(re.findall(r'\d+(?:\.\d+)?', (s or '').lower().replace(',', '.')))


def find_camera(make, model):
    mk, md = _norm(make), _norm(model)
    if not md:
        return None
    best = None
    for c in _db()['cameras']:
        if _norm(c['model']) == md and (not mk or _norm(c['maker']).split()[:1] == mk.split()[:1]):
            return c
        if _norm(c['model']) == md:
            best = best or c
    return best


def find_lens(name, camera=None, focal=None):
    """Best Lensfun lens for the EXIF lens name. Exact (normalised) name first, then a strict
    token match: every number in the name must agree (focal range, aperture)."""
    if not name:
        return None
    n, toks, nums = _norm(name), _tokens(name), _nums(name)
    mount = camera.get('mount') if camera else ''
    best, best_score = None, 0.0
    for l in _db()['lenses']:
        if mount and l['mounts'] and mount not in l['mounts']:
            continue
        for m in l['models']:
            mn = _norm(m)
            if mn == n or _norm(f"{l['maker']} {m}") == n:
                return l
            if nums and _nums(m) != nums:
                continue
            mt = _tokens(m)
            score = len(toks & mt) / max(1, len(toks | mt))
            if score > best_score:
                best, best_score = l, score
    if best is not None and best_score >= 0.6:
        if focal and best['dist']:
            fs = [d[0] for d in best['dist']]
            if not (min(fs) * 0.8 <= focal <= max(fs) * 1.25):
                return None
        return best
    return None


# ----------------------------------------------------------------- interpolation --

def _interp_focal(rows, focal):
    """rows: [[focal, ...params]] (same model). Linear blend between the two nearest focals."""
    rows = sorted(rows, key=lambda r: r[0])
    if focal is None or focal <= rows[0][0]:
        return rows[0]
    if focal >= rows[-1][0]:
        return rows[-1]
    for a, b in zip(rows, rows[1:]):
        if a[0] <= focal <= b[0]:
            t = (focal - a[0]) / max(b[0] - a[0], 1e-6)
            return [focal] + [x + (y - x) * t if isinstance(x, (int, float)) and isinstance(y, (int, float)) else x
                              for x, y in zip(a[1:], b[1:])]
    return rows[-1]


def _dist_at(lens, focal):
    rows = lens['dist']
    if not rows:
        return None
    near = min(rows, key=lambda r: abs(r[0] - (focal or r[0])))
    same = [r for r in rows if r[1] == near[1]]       # blend only rows of the same model
    r = _interp_focal(same, focal)
    return r[1], r[2:]


def _tca_at(lens, focal):
    return _interp_focal(lens['tca'], focal)[1:] if lens['tca'] else None


def _vig_at(lens, focal, fnumber):
    rows = lens['vig']
    if not rows:
        return None
    # farthest focus distance per (focal, aperture), then blend aperture (log scale), then focal
    keep = {}
    for f, a, dist, k1, k2, k3 in rows:
        if (f, a) not in keep or dist > keep[(f, a)][0]:
            keep[(f, a)] = (dist, k1, k2, k3)
    per_focal = {}
    for (f, a), (_, k1, k2, k3) in keep.items():
        per_focal.setdefault(f, []).append((a, k1, k2, k3))
    N = fnumber or 8.0

    def at_aperture(lst):
        lst = sorted(lst)
        if N <= lst[0][0]:
            return list(lst[0][1:])
        if N >= lst[-1][0]:
            return list(lst[-1][1:])
        for a, b in zip(lst, lst[1:]):
            if a[0] <= N <= b[0]:
                t = (math.log(N) - math.log(a[0])) / max(math.log(b[0]) - math.log(a[0]), 1e-6)
                return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
        return list(lst[-1][1:])
    fr = [[f] + at_aperture(lst) for f, lst in per_focal.items()]
    return _interp_focal(fr, focal)[1:]


# ---------------------------------------------------------------------- profile --

class LensProfile:
    def __init__(self, lens, camera, focal, fnumber, fallback=None):
        self.lens, self.camera, self.focal, self.fnumber = lens, camera, focal, fnumber
        self.dist = _dist_at(lens, focal) if lens else None
        self.tca = _tca_at(lens, focal) if lens else None
        self.vig = _vig_at(lens, focal, fnumber) if lens else None
        self.fallback = fallback  # (k1, k2) of the old built-in S1 measurement

    @property
    def name(self):
        if self.lens:
            return f"{self.lens['maker']} {self.lens['models'][0]}"
        return 'built-in Panasonic S1 profile' if self.fallback else 'none'

    def describe(self):
        parts = []
        if self.dist:
            parts.append('distortion')
        if self.vig:
            parts.append('vignetting')
        if self.tca:
            parts.append('colour fringes')
        return f"{self.name} @ {self.focal or '?'}mm f/{self.fnumber or '?'}: " + (', '.join(parts) or 'no data')

    # --- coordinate scales (image pixels -> calibration units)
    def _scales(self, w, h):
        img_crop = (self.camera or {}).get('crop') or (self.lens or {}).get('crop') or 1.0
        img_aspect = max(w, h) / min(w, h)
        cal_crop = (self.lens or {}).get('crop') or img_crop
        cal_aspect = (self.lens or {}).get('aspect') or 1.5
        short_mm = lambda crop, asp: _FF_DIAG / crop / math.hypot(1.0, asp)
        half_short_px = min(w, h) / 2.0
        px_per_mm = half_short_px / (short_mm(img_crop, img_aspect) / 2.0)
        # Hugin units: r=1 at half the calibration sensor's short side
        hugin = 1.0 / ((short_mm(cal_crop, cal_aspect) / 2.0) * px_per_mm)
        # pa vignetting units: r=1 at the calibration sensor's corner
        pa = 1.0 / ((_FF_DIAG / cal_crop / 2.0) * px_per_mm)
        return hugin, pa

    def _center(self, w, h):
        cx = cy = 0.0
        if self.lens:
            cx, cy = self.lens.get('center') or (0.0, 0.0)
        size = min(w, h)
        return (w - 1) / 2.0 + size / 2.0 * cx, (h - 1) / 2.0 + size / 2.0 * cy

    # --- vignetting, on linear data
    def devignette(self, lin):
        if not self.vig:
            return lin
        k1, k2, k3 = self.vig
        h, w = lin.shape[:2]
        _, pa = self._scales(w, h)
        cx, cy = self._center(w, h)
        out = lin if lin.flags.writeable else lin.copy()
        xs = ((np.arange(w, dtype=np.float32) - cx) * pa) ** 2
        for y0 in range(0, h, 256):
            y1 = min(h, y0 + 256)
            ys = ((np.arange(y0, y1, dtype=np.float32) - cy) * pa) ** 2
            r2 = ys[:, None] + xs[None, :]
            v = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            out[y0:y1] /= np.maximum(v, 0.2)[..., None]
        return out

    # --- distortion (+ TCA), geometric
    def _rd(self, ru):
        """Undistorted radius (Hugin units) -> distorted radius, per Lensfun model."""
        if not self.dist:
            return ru
        model, p = self.dist
        if model == 'p':
            a, b, c = p
            return ru * (a * ru ** 3 + b * ru ** 2 + c * ru + 1 - a - b - c)
        if model == '3':
            (k1,) = p
            return ru * (1 - k1 + k1 * ru ** 2)
        k1, k2 = p
        return ru * (1 + k1 * ru ** 2 + k2 * ru ** 4)

    def _tca_scale(self, rd, ch):
        if not self.tca:
            return 1.0
        vr, cr, br, vb, cb, bb = self.tca
        v, c, b = (vr, cr, br) if ch == 0 else (vb, cb, bb)
        return b * rd * rd + c * rd + v

    def _autoscale(self, w, h, hugin, cx, cy):
        """Zoom so every border pixel samples inside the photo, in all three colours."""
        n = 96
        bx = np.concatenate([np.linspace(0, w - 1, n), np.full(n, w - 1), np.linspace(0, w - 1, n), np.zeros(n)])
        by = np.concatenate([np.zeros(n), np.linspace(0, h - 1, n), np.full(n, h - 1), np.linspace(0, h - 1, n)])
        dx, dy = (bx - cx) * hugin, (by - cy) * hugin
        ru0 = np.hypot(dx, dy)
        sc = 1.0
        for _ in range(8):
            ru = ru0 * sc
            rd = self._rd(ru)
            worst = 0.0
            for ch in (0, 1, 2):
                k = rd * (self._tca_scale(rd, ch) if ch != 1 else 1.0) / np.maximum(ru0, 1e-9)
                sx = cx + dx / hugin * k
                sy = cy + dy / hugin * k
                worst = max(worst, float(np.max(np.maximum(np.abs(sx - (w - 1) / 2) / ((w - 1) / 2),
                                                           np.abs(sy - (h - 1) / 2) / ((h - 1) / 2)))))
            if abs(worst - 1) < 1e-4:
                break
            sc /= worst
        return sc

    def undistort(self, img):
        if not (self.dist or self.tca):
            return img
        h, w = img.shape[:2]
        hugin, _ = self._scales(w, h)
        cx, cy = self._center(w, h)
        sc = self._autoscale(w, h, hugin, cx, cy)
        out = np.empty_like(img)
        xs = (np.arange(w, dtype=np.float32) - cx) * hugin
        chans = cv2.split(img) if (self.tca and img.ndim == 3) else None
        for y0 in range(0, h, 512):
            y1 = min(h, y0 + 512)
            ys = (np.arange(y0, y1, dtype=np.float32) - cy) * hugin
            X = np.broadcast_to(xs[None, :], (y1 - y0, w))
            Y = np.broadcast_to(ys[:, None], (y1 - y0, w))
            ru0 = np.sqrt(X * X + Y * Y)
            ru = ru0 * sc
            rd = self._rd(ru)
            k = np.where(ru0 > 1e-9, rd / np.maximum(ru0, 1e-9), sc).astype(np.float32)
            if chans is None:
                mx = (cx + X / hugin * k).astype(np.float32)
                my = (cy + Y / hugin * k).astype(np.float32)
                out[y0:y1] = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            else:
                res = []
                for ch in range(3):
                    kc = k * (self._tca_scale(rd, ch).astype(np.float32) if ch != 1 else 1.0)
                    mx = (cx + X / hugin * kc).astype(np.float32)
                    my = (cy + Y / hugin * kc).astype(np.float32)
                    res.append(cv2.remap(chans[ch], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
                out[y0:y1] = cv2.merge(res)
        return out


_CACHE = {}


def profile_for(info):
    """LensProfile for a photo's metadata dict (make, model, lens, focal, fnumber), or None."""
    if os.environ.get('HSH_LENS_DB', '1') == '0':
        return None
    info = info or {}
    key = tuple(info.get(k) for k in ('make', 'model', 'lens', 'focal', 'fnumber'))
    if key in _CACHE:
        return _CACHE[key]
    if len(_CACHE) > 64:
        _CACHE.clear()
    _CACHE[key] = prof = _profile_for(info)
    return prof


def _profile_for(info):
    cam = find_camera(info.get('make', ''), info.get('model', ''))
    lens = find_lens(info.get('lens', ''), cam, info.get('focal'))
    if lens is None:
        return None
    prof = LensProfile(lens, cam, info.get('focal'), info.get('fnumber'))
    print(f'[lens] {prof.describe()}')
    return prof
