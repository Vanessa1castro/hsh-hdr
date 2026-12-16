"""Reading RAW files: metadata (for grouping brackets) and linear image data.

Panasonic RW2 files from the Lumix S1 (14-bit, "v6" compression) are decoded by
our own decoder in rw2.py. Every other camera (Canon CR2/CR3, Nikon NEF, Sony ARW,
Fujifilm RAF, DNG, other Panasonic models...) goes through LibRaw via `rawpy`.
"""
import datetime
import os
import struct

import cv2
import numpy as np

import rw2

RAW_EXTS = {'.rw2', '.cr2', '.cr3', '.nef', '.nrw', '.arw', '.srf', '.sr2', '.raf',
            '.orf', '.dng', '.pef', '.rwl', '.3fr', '.iiq', '.erf', '.mef', '.mos', '.srw', '.x3f'}

# sRGB(D65) -> XYZ
_XYZ_RGB = np.array([[0.412453, 0.357580, 0.180423],
                     [0.212671, 0.715160, 0.072169],
                     [0.019334, 0.119193, 0.950227]])
# Adobe-style XYZ->camera matrix for the Panasonic DC-S1 (x10000)
_S1_CAM_XYZ = [9744, -3905, -779, -4899, 12807, 2324, -798, 1630, 5827]


def _cam_to_srgb(coeffs):
    cam_xyz = np.array(coeffs, float).reshape(3, 3) / 10000
    cam_rgb = cam_xyz @ _XYZ_RGB
    cam_rgb = cam_rgb / cam_rgb.sum(1, keepdims=True)
    return np.linalg.inv(cam_rgb).T.astype(np.float32)  # use as: rgb_row @ M


_M_S1 = _cam_to_srgb(_S1_CAM_XYZ)


def is_raw(name):
    return os.path.splitext(name)[1].lower() in RAW_EXTS


# ---------------------------------------------------------------- metadata --

def _tiff_tags(d, off, endian):
    """Minimal TIFF IFD reader (both byte orders). Returns {tag: value}."""
    tags = {}
    try:
        n = struct.unpack(endian + 'H', d[off:off + 2])[0]
    except struct.error:
        return tags
    if n > 1000:
        return tags
    for k in range(n):
        e = d[off + 2 + 12 * k: off + 14 + 12 * k]
        if len(e) < 12:
            break
        tag, typ, cnt = struct.unpack(endian + 'HHI', e[:8])
        unit = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}.get(typ, 1)
        sz = unit * cnt
        if sz <= 4:
            raw = e[8:8 + sz]
        else:
            ptr = struct.unpack(endian + 'I', e[8:12])[0]
            raw = d[ptr:ptr + min(sz, 4096)]
        try:
            if typ == 3:
                v = struct.unpack(endian + 'H' * min(cnt, len(raw) // 2), raw[:2 * min(cnt, len(raw) // 2)])
            elif typ == 4:
                v = struct.unpack(endian + 'I' * min(cnt, len(raw) // 4), raw[:4 * min(cnt, len(raw) // 4)])
            elif typ in (5, 10):
                fmt = 'I' if typ == 5 else 'i'
                m = min(cnt, len(raw) // 8)
                vals = struct.unpack(endian + fmt * 2 * m, raw[:8 * m])
                v = [a / b if b else 0.0 for a, b in zip(vals[0::2], vals[1::2])]
            elif typ == 2:
                v = raw.split(b'\0')[0].decode(errors='ignore')
            else:
                v = raw
        except struct.error:
            continue
        tags[tag] = v[0] if isinstance(v, (tuple, list)) and len(v) == 1 else v
    return tags


def _entry(d, off, tag, endian):
    """(type, count, value-or-offset) of one tag in an IFD, or None."""
    try:
        n = struct.unpack(endian + 'H', d[off:off + 2])[0]
        for k in range(min(n, 1000)):
            t, typ, cnt, val = struct.unpack(endian + 'HHII', d[off + 2 + 12 * k: off + 14 + 12 * k])
            if t == tag:
                return typ, cnt, val
    except struct.error:
        pass
    return None


def _clean_str(v):
    return v.strip().strip('\0').strip() if isinstance(v, str) else ''


def _lens_from_exif(t, exif_off, endian):
    """Lens name: standard LensModel tag, else the Panasonic/Olympus maker note."""
    ex = _tiff_tags(t, exif_off, endian)
    lens = _clean_str(ex.get(0xa434))
    if lens:
        return lens
    e = _entry(t, exif_off, 0x927c, endian)
    if not e:
        return ''
    mn = e[2]
    if t[mn:mn + 9] == b'Panasonic':           # header, then an IFD; offsets from the TIFF start
        lens = _clean_str(_tiff_tags(t, mn + 12, endian).get(0x51))
    return lens


def read_info(path):
    """Best-effort metadata: exposure (s), capture time, focal length, aperture, make/model, lens."""
    info = {'exposure': None, 'time': None, 'focal': None, 'model': '', 'make': '', 'lens': '', 'fnumber': None}
    try:
        with open(path, 'rb') as fh:
            d = fh.read(96 * 1024 * 1024)  # EXIF usually sits near the start; some cameras put it further in
        if d[:4] == b'IIU\x00':  # Panasonic RW2
            endian = '<'
        elif d[:2] == b'II':
            endian = '<'
        elif d[:2] == b'MM':
            endian = '>'
        else:
            return info
        off = struct.unpack(endian + 'I', d[4:8])[0]
        t0 = _tiff_tags(d, off, endian)
        info['make'] = str(t0.get(0x10f, '')).strip()
        info['model'] = str(t0.get(0x110, '')).strip()
        exif_ptr = t0.get(0x8769)
        ex = _tiff_tags(d, exif_ptr, endian) if isinstance(exif_ptr, int) else {}
        info['exposure'] = ex.get(0x829a) if isinstance(ex.get(0x829a), float) else None
        iso = ex.get(0x8827)
        if info['exposure'] and isinstance(iso, int) and iso > 0:
            info['exposure'] = info['exposure'] * iso / 100.0  # brackets may vary ISO, not shutter
        info['focal'] = ex.get(0x920a) if isinstance(ex.get(0x920a), float) else None
        info['fnumber'] = ex.get(0x829d) if isinstance(ex.get(0x829d), float) else None
        try:
            info['lens'] = _lens_from_exif(d, exif_ptr, endian) if isinstance(exif_ptr, int) else ''
            if not info['lens'] and d[:4] == b'IIU\x00':   # RW2: lens sits in the preview JPEG's EXIF
                e = _entry(d, off, 0x2e, endian)
                if e:
                    j = d[e[2]:e[2] + e[1]]
                    i = j.find(b'Exif\0\0')
                    if i >= 0:
                        t = j[i + 6:]
                        en = '<' if t[:2] == b'II' else '>'
                        t0j = _tiff_tags(t, struct.unpack(en + 'I', t[4:8])[0], en)
                        if isinstance(t0j.get(0x8769), int):
                            info['lens'] = _lens_from_exif(t, t0j[0x8769], en)
                            if info['fnumber'] is None:
                                fn = _tiff_tags(t, t0j[0x8769], en).get(0x829d)
                                info['fnumber'] = fn if isinstance(fn, float) else None
        except Exception:
            pass
        ts = ex.get(0x9003) or t0.get(0x132)
        if isinstance(ts, str):
            try:
                info['time'] = datetime.datetime.strptime(ts.strip(), '%Y:%m:%d %H:%M:%S')
            except ValueError:
                pass
    except OSError:
        pass
    return info


# ------------------------------------------------------------- image data --

def _rw2_supported(path):
    try:
        _, t, _ = rw2.read_meta(path)
        return t.get(0xb) == 34316 and t.get(0x2d) == 6 and t.get(0xa) == 14
    except Exception:
        return False


def _load_rw2(path):
    raw, m = rw2.decode(path)
    r = raw[m['top']:m['bottom'], m['left']:m['right']].astype(np.float32)
    del raw
    bl = float(np.mean(m['black']))
    r = np.clip((r - bl) / (m['white'] - bl), 0, 1)
    rgb = cv2.cvtColor((r * 65535).astype(np.uint16), cv2.COLOR_BayerBG2RGB_EA).astype(np.float32) / 65535
    del r
    wb = np.array(m['wb'], np.float32) / m['wb'][1]
    rgb = np.minimum(rgb * wb, 1.0)  # clip after WB so blown highlights stay neutral
    lin = np.clip(rgb.reshape(-1, 3) @ _M_S1, 0, None).reshape(rgb.shape)
    return lin.astype(np.float32)


def _load_libraw(path):
    import rawpy  # installed on the server; not needed for the Lumix S1
    with rawpy.imread(path) as raw:
        out = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16,
                              use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB,
                              highlight_mode=rawpy.HighlightMode.Clip, user_flip=None)
    return out.astype(np.float32) / 65535.0


def _load_embedded_jpeg(path):
    """Fallback for cameras the RAW decoder doesn't know yet: the camera's own
    full-size JPEG preview inside the RAW file."""
    import io
    from PIL import Image
    with open(path, 'rb') as fh:
        d = fh.read()
    best, i = None, 0
    while True:
        i = d.find(b'\xff\xd8\xff', i)
        if i < 0:
            break
        try:
            im = Image.open(io.BytesIO(d[i:i + 40_000_000]))
            if best is None or im.size[0] > best.size[0]:
                im.load()
                best = im.convert('RGB')
        except Exception:
            pass
        i += 3
    if best is None or best.size[0] < 2000:
        raise ValueError('This RAW format is not supported yet')
    rgb = np.asarray(best).astype(np.float32) / 255.0
    return np.power(rgb, 2.2) / 1.6  # undo display gamma; pipeline re-applies x1.6


def load_linear(path):
    """Linear-light sRGB float32 image in [0, 1+], white balance applied."""
    if path.lower().endswith('.rw2') and _rw2_supported(path):
        return _load_rw2(path)
    try:
        return _load_libraw(path)
    except Exception:
        return _load_embedded_jpeg(path)


def thumbnail(path, max_bytes=8 * 1024 * 1024):
    """Small grey picture from the camera's embedded preview JPEG (works on the first few MB of
    a RAW, as downloaded for grouping). None if there is none."""
    try:
        with open(path, 'rb') as fh:
            d = fh.read(max_bytes)
    except OSError:
        return None
    i = 0
    best = None
    while True:
        i = d.find(b'\xff\xd8\xff', i)
        if i < 0:
            break
        j = d.find(b'\xff\xd9', i)
        chunk = d[i:(j + 2) if j > 0 else len(d)]
        im = cv2.imdecode(np.frombuffer(chunk, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4) if len(chunk) > 2000 else None
        if im is not None and im.shape[1] >= 120 and (best is None or im.shape[1] > best.shape[1]):
            best = im
            if im.shape[1] >= 300:
                break
        i += 3
    if best is None:
        return None
    w = 256
    return cv2.resize(best, (w, max(1, round(best.shape[0] * w / best.shape[1]))), interpolation=cv2.INTER_AREA)


def quick_brightness(path):
    """Cheap exposure proxy when EXIF is missing: mean raw level."""
    try:
        import rawpy
        with rawpy.imread(path) as raw:
            v = raw.raw_image_visible
            return float(v[::16, ::16].mean())
    except Exception:
        if path.lower().endswith('.rw2'):
            try:
                raw, _ = rw2.decode(path)
                return float(raw[::16, ::16].mean())
            except Exception:
                return 0.0
        return 0.0
