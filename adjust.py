"""QC adjustments (Camera Raw style sliders) applied to a finished photo.

The same maths runs in the browser (app.js, `adjustPixels`) for the live preview, so what
QC sees while dragging is what gets saved. Every slider goes from -100 to +100 (exposure in
stops, -3 to +3); 0 means "no change". Works on 8-bit sRGB in horizontal strips so a full
24 MP photo needs only a few hundred MB of memory.
"""
import cv2
import numpy as np

SLIDERS = ('exposure', 'brightness', 'contrast', 'highlights', 'shadows', 'whites', 'blacks',
           'temperature', 'tint', 'vibrance', 'saturation', 'clarity')
LIMITS = {k: (-100.0, 100.0) for k in SLIDERS}
LIMITS['exposure'] = (-3.0, 3.0)
CLARITY_WIDTH = 1600        # clarity is measured on this width, in the browser and here


def clean(settings):
    """Only known sliders, as numbers inside their range; zeros dropped."""
    out = {}
    for k in SLIDERS:
        try:
            v = float((settings or {}).get(k, 0) or 0)
        except (TypeError, ValueError):
            continue
        lo, hi = LIMITS[k]
        v = round(min(hi, max(lo, v)), 2)
        if v:
            out[k] = v
    return out


def _clarity_base(lum, w):
    """Blurred luminance for clarity, measured at CLARITY_WIDTH like the browser preview."""
    h0, w0 = lum.shape
    sw = min(CLARITY_WIDTH, w0)
    sh = max(1, round(h0 * sw / w0))
    small = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sw / 100.0)
    return cv2.resize(small, (w0, h0), interpolation=cv2.INTER_LINEAR)


def _stage1(x, s):
    """Tone and white balance: everything before clarity. x float32 RGB 0..1."""
    g = lambda k: s.get(k, 0.0) / 100.0
    t, ti = g('temperature'), g('tint')
    if t or ti:
        x = x * np.array([1 + 0.12 * t, 1 - 0.08 * ti, 1 - 0.12 * t], np.float32)
    e = s.get('exposure', 0.0)
    if e:  # in light, not in screen values
        x = np.power(np.power(np.clip(x, 0, None), 2.2) * (2.0 ** e), 1 / 2.2)
    x = np.clip(x, 0, 1)
    b = g('brightness')
    if b:  # mid-tones up/down, black and white stay
        x = np.power(x, 1.0 / (1.0 + 0.6 * b) if b > 0 else 1.0 - 0.6 * b)
    c = g('contrast')
    if c:  # S-curve around the middle
        a = c * (0.9 if c > 0 else 0.45)
        x = x + 2 * a * x * (1 - x) * (2 * x - 1)
    h, sh = g('highlights'), g('shadows')
    if h or sh:  # on brightness, colours keep their mix
        L = x.mean(-1, keepdims=True)
        wh = np.clip((L - 0.45) / 0.55, 0, 1) ** 2
        ws = np.clip((0.55 - L) / 0.55, 0, 1) ** 2
        dL = 0.0
        if h:
            dL = dL + 0.30 * h * wh * ((1 - L) if h > 0 else L)
        if sh:
            dL = dL + 0.40 * sh * ws * ((1 - L) if sh > 0 else L)
        Ln = np.clip(L + dL, 0, 1)
        x = x * (Ln / np.maximum(L, 1e-4))
    wv, bv = g('whites'), g('blacks')
    if wv:
        x = x * (1 + 0.25 * wv * x * x)
    if bv:
        x = x + 0.12 * bv * (1 - x) ** 3
    return np.clip(x, 0, 1)


def _stage2(x, s, blur=None):
    """Clarity (needs the blurred luminance of stage-1 result), then vibrance/saturation."""
    g = lambda k: s.get(k, 0.0) / 100.0
    cl = g('clarity')
    if cl and blur is not None:
        L = x.mean(-1, keepdims=True)
        mid = 1 - np.abs(2 * L - 1)
        x = np.clip(x + (0.8 * cl) * (L - blur[..., None]) * mid, 0, 1)
    v, sa = g('vibrance'), g('saturation')
    if v or sa:
        L = x.mean(-1, keepdims=True)
        chroma = x.max(-1, keepdims=True) - x.min(-1, keepdims=True)
        k = 1 + sa + v * (1 - np.clip(chroma * 2.0, 0, 1))
        x = L + (x - L) * k
    return np.clip(x, 0, 1)


def apply(img, settings):
    """img: uint8 RGB (H, W, 3). Returns a new uint8 RGB image."""
    s = clean(settings)
    if not s:
        return img.copy()
    h, w = img.shape[:2]
    blur = None
    if s.get('clarity'):
        # pass 1: brightness after the tone sliders, blurred (what clarity compares against)
        lum = np.empty((h, w), np.float32)
        for y0 in range(0, h, 512):
            y1 = min(h, y0 + 512)
            lum[y0:y1] = _stage1(img[y0:y1].astype(np.float32) / 255.0, s).mean(-1)
        blur = _clarity_base(lum, w)
        del lum
    out = np.empty_like(img)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        x = _stage1(img[y0:y1].astype(np.float32) / 255.0, s)
        x = _stage2(x, s, None if blur is None else blur[y0:y1])
        out[y0:y1] = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out
