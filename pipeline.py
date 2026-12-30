"""HSH HDR engine: group brackets -> align -> exposure fusion -> AutoHDR-style finish.

The look (brightness, white walls, honey floors, soft contrast, straight lines) was
tuned against reference edits supplied by HSH.
"""
import gc
import logging
import os

import cv2
import numpy as np

import lenscorr
import raw_io

# ------------------------------------------------------------------ grouping --


def same_view(a, b):
    """True if two preview thumbnails (grey, 256 px wide) show the same view at different
    exposures, False if not, None if it cannot tell. Compares edges of log-brightness (does not
    care about exposure) and how far they are shifted."""
    if a is None or b is None:
        return None

    def prep(g):
        g = g.astype(np.float32) / 255.0
        valid = cv2.erode(((g > 0.03) & (g < 0.95)).astype(np.float32), np.ones((3, 3), np.uint8))
        lg = np.log(np.clip(g, 0.01, 1))
        return np.hypot(cv2.Sobel(lg, cv2.CV_32F, 1, 0), cv2.Sobel(lg, cv2.CV_32F, 0, 1)) * valid
    # a very dark bracket (window exposure) has too little usable picture to judge: cannot tell
    for g_ in (a, b):
        gg = g_.astype(np.float32) / 255.0
        if float(((gg > 0.03) & (gg < 0.95)).mean()) < 0.25 or float(np.median(gg)) < 0.06:
            return None
    A, B = prep(a), prep(b)
    if A.shape != B.shape:
        B = cv2.resize(B, (A.shape[1], A.shape[0]))
    (dx, dy), resp = cv2.phaseCorrelate(A, B, cv2.createHanningWindow((A.shape[1], A.shape[0]), cv2.CV_32F))
    return bool(np.hypot(dx, dy) < 5.0 and resp > 0.05)


def group_brackets(paths, per_set=0, gap_s=8.0, infos=None):
    """Split RAW files into bracket sets.

    per_set > 0  -> fixed-size sets in capture/file order.
    per_set == 0 -> automatic: a new set starts when there is a pause of more than
                    `gap_s` seconds, or the exposure repeats one already in the set.
    """
    items = []
    for p in paths:
        inf = infos[p] if infos and p in infos else raw_io.read_info(p)
        items.append({'path': p, **inf})
    items.sort(key=lambda it: ((it['time'] or 0) and it['time'].timestamp(), os.path.basename(it['path'])))
    if not items:
        return []
    if per_set and per_set > 0:
        return [[it for it in items[i:i + per_set]] for i in range(0, len(items), per_set)]
    if any(it['exposure'] is None for it in items):
        for it in items:  # fall back to raw brightness as the exposure proxy
            it['exposure'] = raw_io.quick_brightness(it['path']) or 1.0
    thumbs = {}

    def thumb(it):
        if it['path'] not in thumbs:
            thumbs[it['path']] = raw_io.thumbnail(it['path'])
        return thumbs[it['path']]

    def _cam(o):
        return (o.get('make') or '', o.get('model') or '', os.path.splitext(o['path'])[1].lower())

    sets = [[items[0]]]
    last_by_cam = {_cam(items[0]): sets[0]}
    for it in items[1:]:
        # two cameras on one shoot (drone + camera, two photographers) interleave in time: each
        # photo continues the latest set of ITS OWN camera, never another camera's brackets
        cur = last_by_cam.get(_cam(it))
        if cur is None:
            cur = [it]
            sets.append(cur)
            last_by_cam[_cam(it)] = cur
            continue
        prev = cur[-1]
        pause = (it['time'] - prev['time']).total_seconds() if (it['time'] and prev['time']) else 0
        e_new, e_last = it['exposure'] or 1, prev['exposure'] or 1
        # brackets differ by at least ~half a stop; single shots on auto exposure meter almost the same
        repeated = any(abs(np.log(e_new / (o['exposure'] or 1))) < 0.35 for o in cur)
        # brackets show the same view; separate photos taken seconds apart do not (that merge
        # is what doubled the roof on single-shot construction jobs)
        other_view = False
        if pause <= gap_s and not repeated:
            sv = same_view(thumb(prev), thumb(it))
            other_view = sv is False
            # a quick shot more than ~1.3 stops away is an exposure bracket (separate photos on auto
            # exposure meter within a fraction of a stop); thumbnails of a blown bright bracket
            # can't be compared reliably
            if other_view and pause <= 3 and abs(np.log(e_new / e_last)) > 0.9:
                other_view = False
        # brackets come from one camera with one lens setting: a drone photo and a camera photo
        # taken in the same seconds (two photographers, or drone + camera on one shoot) are
        # never one set, even when the quick-exposure-step rule above would join them
        other_cam = False
        fa, fb = it.get('focal'), prev.get('focal')
        if fa and fb and abs(fa - fb) > 0.5:
            other_cam = True
        na, nb = it.get('fnumber'), prev.get('fnumber')
        if na and nb and abs(na - nb) > 0.15 * max(na, nb):
            other_cam = True
        # brackets run in one direction (bright->dark or dark->bright); a reversal starts a new set
        reversed_ = False
        if len(cur) >= 2 and pause > 2:  # shots fired within 2 s belong together in any order
            d_prev = np.sign(np.log(e_last / (cur[-2]['exposure'] or 1)))
            reversed_ = np.sign(np.log(e_new / e_last)) != d_prev
        if pause > gap_s or repeated or reversed_ or other_view or other_cam or len(cur) >= 9:
            sets.append([it])
            last_by_cam[_cam(it)] = sets[-1]
        else:
            cur.append(it)
    return sets


# ------------------------------------------------------------------ merging --

def _srgb_gamma(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def _align_ecc(ref, f):
    """Old method: translation only, found at quarter size. Returns the 2x3 warp (f -> ref) or None."""
    rg = cv2.resize(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), None, fx=0.25, fy=0.25)
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), None, fx=0.25, fy=0.25)
    g = g * (np.median(rg) / max(np.median(g), 1e-4))
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(np.clip(rg, 0, 1).astype(np.float32),
                                       np.clip(g, 0, 1).astype(np.float32), warp,
                                       cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        return None
    warp[:, 2] *= 4
    if np.abs(warp[:, 2]).max() > 0.3 and np.abs(warp[:, 2]).max() < 200:
        # ECC gives ref->f; invert to f->ref like the feature method
        return cv2.invertAffineTransform(warp)
    return None


def _feat_gray(img, scale):
    """Grey version for matching across exposures: brightness evened out, local contrast boosted."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    valid = (g > 0.02) & (g < 0.97)            # blown and black areas have no reliable detail
    med = float(np.median(g[valid])) if valid.sum() > 1000 else float(np.median(g))
    g = np.clip(g * (0.45 / max(med, 1e-4)), 0, 1)
    g8 = (g * 255).astype(np.uint8)
    g8 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g8)
    return g8, cv2.erode(valid.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))


def _align_features(ref, f):
    """Shift + rotation + tiny zoom between two brackets from matched points (ORB + RANSAC).
    Returns the 2x3 warp (f -> ref) at full size, or None when it is not trustworthy."""
    h, w = ref.shape[:2]
    scale = min(1.0, 1600.0 / w)
    a, ma = _feat_gray(ref, scale)
    b, mb = _feat_gray(f, scale)
    orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    ka, da = orb.detectAndCompute(a, ma)
    kb, db = orb.detectAndCompute(b, mb)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 40:
        return None
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                         maxIters=4000, confidence=0.995)
    if M is None or inl is None:
        return None
    n_in = int(inl.sum())
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    zoom = float(np.hypot(M[0, 0], M[1, 0]))
    shift = float(np.hypot(M[0, 2], M[1, 2])) / scale
    if n_in < 40 or n_in < 0.2 * len(good) or abs(rot) > 3 or abs(zoom - 1) > 0.03 or shift > 0.06 * w:
        return None
    M = M.astype(np.float32).copy()
    M[:, 2] /= scale
    _align.last = f'{n_in} points, shift {shift:.1f}px, rotation {rot:.2f}deg'
    return M


def _align(frames):
    """Line up every bracket with the middle one. Matched points first (handles a slightly
    turned or moved camera), the old translation-only method as a backup."""
    ref = frames[len(frames) // 2]
    h, w = ref.shape[:2]
    out = []
    for f in frames:
        if f is ref:
            out.append(f)
            continue
        _align.last = ''
        M = None
        try:
            M = _align_features(ref, f)
        except cv2.error:
            M = None
        how = 'points'
        if M is None:
            M, how = _align_ecc(ref, f), 'fallback'
        if M is not None and (np.abs(M[:, 2]).max() > 0.3 or abs(M[0, 1]) > 1e-4):
            print(f'[align] bracket moved: {_align.last or how}')
            f = cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out.append(f)
    return out


def _gauss_pyr(img, n):
    g = [img]
    for _ in range(n):
        g.append(cv2.pyrDown(g[-1]))
    return g


def _lap_pyr(img, n):
    g = _gauss_pyr(img, n)
    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(n)]
    lap.append(g[-1])
    return lap


def _fuse(frames, n=9):
    """Exposure fusion. `frames` sorted brightest -> darkest, display-referred [0,1]."""
    ws = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        c = np.abs(cv2.Laplacian(gray, cv2.CV_32F)) + 1e-3
        s = f.std(2) + 1e-3
        e = np.exp(-((f - 0.5) ** 2) / (2 * 0.2 ** 2)).prod(2)
        ws.append((c ** 0.6) * (s ** 0.4) * e + 1e-12)
    W = np.sum(ws, 0)
    fr = [w / W for w in ws]
    del ws
    # window recovery: where the brightest frame is blown out, lean on the darkest one
    lb = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY), None, fx=0.25, fy=0.25,
                    interpolation=cv2.INTER_AREA)
    cm = cv2.GaussianBlur(np.clip((lb - 0.90) / 0.08, 0, 1), (0, 0), 1.0)
    cm = np.clip(cv2.resize(cm, (W.shape[1], W.shape[0]), interpolation=cv2.INTER_LINEAR), 0, 1) * 0.6
    fr = [w * (1 - cm) for w in fr]
    fr[-1] = fr[-1] + cm
    del cm, W
    acc = None
    for f, w in zip(frames, fr):
        gp = _gauss_pyr(w, n)
        lp = _lap_pyr(f, n)
        if acc is None:
            acc = [l * g[..., None] for l, g in zip(lp, gp)]
        else:
            for i in range(len(acc)):
                acc[i] += lp[i] * gp[i][..., None]
        del gp, lp
        gc.collect()
    out = acc[-1]
    for i in range(n - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc[i].shape[1], acc[i].shape[0])) + acc[i]
    return np.clip(out, 0, 1)



def _deblotch(fused, frames, sigma_frac=0.035, verbose=False):
    """Make large-scale brightness and colour follow the true scene light (a radiance
    merge of all brackets); the exposure fusion keeps only texture and local detail."""
    h, w = fused.shape[:2]
    sw = 800; sh = int(round(sw * h / w))
    sm = [cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) for f in frames]
    lin = [_srgb_lin(f) for f in sm]
    vmax = [f.max(2) for f in sm]
    # relative exposure between consecutive brackets, measured from the pixels themselves
    scale = [1.0]
    for k in range(len(sm) - 1):
        a, b = lin[k].mean(2), lin[k + 1].mean(2)
        m = (vmax[k] < 0.9) & (vmax[k] > 0.08) & (vmax[k + 1] > 0.04) & (vmax[k + 1] < 0.9)
        r = float(np.median(a[m] / np.maximum(b[m], 1e-5))) if m.sum() > 200 else 3.0
        scale.append(scale[-1] * max(r, 1.0))
    num = np.zeros_like(lin[0]); den = np.zeros((sh, sw, 1), np.float32)
    for k, (L, v) in enumerate(zip(lin, vmax)):
        wgt = np.exp(-((v - 0.5) ** 2) / (2 * 0.22 ** 2))
        if k < len(lin) - 1:
            wgt = wgt * (v < 0.95)
        wgt = np.maximum(wgt, 1e-4 if k == len(lin) - 1 else 0)[..., None]
        num += wgt * L * scale[k]; den += wgt
    R = num / np.maximum(den, 1e-6)
    Lr = np.maximum(R.mean(2), 1e-6)
    fs = cv2.resize(fused, (sw, sh), interpolation=cv2.INTER_AREA)
    Lf = np.maximum(fs.mean(2), 1e-4)
    # one global, smooth, increasing curve: true light level -> the fusion's typical brightness
    lr = np.log(Lr).ravel(); lf = Lf.ravel()
    qs = np.quantile(lr, np.linspace(0, 1, 41))
    cx, cy = [], []
    for a, b in zip(qs[:-1], qs[1:]):
        m = (lr >= a) & (lr <= b)
        if m.sum() > 20:
            cx.append(float(np.median(lr[m]))); cy.append(float(np.median(lf[m])))
    cy = np.maximum.accumulate(np.array(cy))
    G = np.interp(np.log(Lr), cx, cy).astype(np.float32)
    G = np.maximum(G, 1e-4)
    sig = sigma_frac * sw
    # windows / lamps keep the fusion's own (recovered) rendering
    keep = np.clip((Lf - 0.72) / 0.12, 0, 1)
    # mainly lift areas the fusion left too dark (shadow patches, halos); only darken very little,
    # so light floors and bright rooms keep their airy look
    raw_c = np.clip(np.log(G) - np.log(Lf), -0.8, 0.8)
    # truly dark things (black fixtures, dark wood, deep corners) are not lifted: lifting them
    # would raise the black point and make the whole photo duller
    # smooth the correction using only room pixels (no dark ring around windows)
    corr = cv2.GaussianBlur(raw_c * (1 - keep), (0, 0), sig) / np.maximum(cv2.GaussianBlur(1 - keep, (0, 0), sig), 1e-3)
    corr = corr * (1 - cv2.GaussianBlur(keep, (0, 0), 1.5))
    # edge-aware fine pass: removes the narrow dark/bright halos the fusion leaves along
    # door frames and window edges, while keeping real edges (guided by the true light map)
    fine = _gf(np.log(G).astype(np.float32), ((raw_c - corr) * (1 - keep)).astype(np.float32), 5, 0.01)
    corr = corr + fine * (1 - cv2.GaussianBlur(keep, (0, 0), 1.5))
    # colour: walls and ceilings lit by mixed daylight / bulbs get blue and orange zones.
    # Pull the large-scale tint of near-neutral surfaces back to neutral; real colours stay.
    lb = cv2.cvtColor(np.clip(fs * np.exp(corr)[..., None], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    ab_lo = cv2.GaussianBlur(lb[..., 1:], (0, 0), sig)
    C_lo = np.hypot(ab_lo[..., 0], ab_lo[..., 1])
    ref = np.median(ab_lo[(C_lo < 12) & (lb[..., 0] > 50)], axis=0) if ((C_lo < 12) & (lb[..., 0] > 50)).sum() > 100 else np.zeros(2)
    # near-neutral surfaces; bright painted surfaces (white doors / walls lit warm or cool) count up to higher colour
    cmax = 16 + 8 * np.clip((lb[..., 0] - 70) / 10, 0, 1)
    neutral = np.clip((cmax - C_lo) / 8, 0, 1) * np.clip((lb[..., 0] - 35) / 15, 0, 1) * (1 - keep)
    dab = -cv2.GaussianBlur((ab_lo - ref) * 0.8 * neutral[..., None], (0, 0), sig)
    # window views: outdoor shade reads blue next to warm room light; take most of the blue out
    win_soft = cv2.GaussianBlur(keep, (0, 0), 2)
    blue_shift = np.minimum(cv2.GaussianBlur(lb[..., 2], (0, 0), 4) - ref[1], 0)
    dab[..., 1] -= 0.65 * blue_shift * win_soft
    if verbose:
        print('scales', [round(s, 2) for s in scale], 'corr range', float(corr.min()), float(corr.max()))
    # second, sharper pass at higher resolution for the thin halos along door frames and windows:
    # wherever the fusion is darker/brighter than the true light right next to an edge, follow
    # the true light (edge-aware, so real edges and texture stay)
    mw = 2000; mh = int(round(mw * h / w))
    corr_m = cv2.resize(corr, (mw, mh), interpolation=cv2.INTER_CUBIC)
    smm = [cv2.resize(f, (mw, mh), interpolation=cv2.INTER_AREA) for f in frames]
    num = 0; den = 0
    for k, f in enumerate(smm):
        v = f.max(2)
        wgt = np.exp(-((v - 0.5) ** 2) / (2 * 0.22 ** 2))
        if k < len(smm) - 1:
            wgt = wgt * np.clip((0.95 - v) / 0.04, 0, 1)
        wgt = np.maximum(wgt, 1e-4 if k == len(smm) - 1 else 0)
        num = num + wgt * _srgb_lin(f).mean(2) * scale[k]; den = den + wgt
    del smm
    Lr_m = np.maximum(num / np.maximum(den, 1e-6), 1e-6)
    G_m = np.maximum(np.interp(np.log(Lr_m), cx, cy).astype(np.float32), 1e-4)
    Lf_m = np.maximum(cv2.resize(fused, (mw, mh), interpolation=cv2.INTER_AREA).mean(2), 1e-4)
    keep_m = cv2.resize(keep, (mw, mh), interpolation=cv2.INTER_LINEAR)
    res = np.clip(np.log(G_m) - np.log(Lf_m) - corr_m, -0.35, 0.35) * (1 - keep_m)
    lg = np.log(G_m).astype(np.float32)
    # edge zone: within a few pixels of a strong brightness edge in the true light map
    gx = cv2.Sobel(lg, cv2.CV_32F, 1, 0); gy = cv2.Sobel(lg, cv2.CV_32F, 0, 1)
    zone = cv2.GaussianBlur(cv2.dilate((np.hypot(gx, gy) > 0.6).astype(np.float32), np.ones((25, 25), np.uint8)), (0, 0), 6)
    fine2 = _gf(lg, (res * zone).astype(np.float32), 8, 0.02) * zone
    corr = cv2.resize(corr_m + fine2, (w, h), interpolation=cv2.INTER_CUBIC)
    del Lr_m, G_m, Lf_m, res, lg, gx, gy, zone, fine2, corr_m
    dab = cv2.resize(dab, (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.empty_like(fused)
    for y0 in range(0, h, 512):
        f = np.clip(fused[y0:y0 + 512] * np.exp(corr[y0:y0 + 512])[..., None], 0, 1).astype(np.float32)
        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
        lab[..., 1:] += dab[y0:y0 + 512]
        out[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    # keep the black point where the fusion had it: the later tone step sets contrast from the
    # darkest pixels, and lifting them would flatten the whole photo
    pf = float(np.percentile(fs.mean(2), 0.2))
    pd = float(np.percentile(cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA).mean(2), 0.2))
    if pd > pf:
        for y0 in range(0, h, 512):
            Y = out[y0:y0 + 512].mean(2, keepdims=True)
            out[y0:y0 + 512] = np.clip(out[y0:y0 + 512] - (pd - pf) * np.clip(1 - Y / 0.5, 0, 1), 0, 1)
    return out



def _blend_render(frames, scales_from=None):
    """How an editor blends brackets: start from the brightest photo and, only where it is
    blown out, take the same spot from the next darker photo (scaled to the same exposure).
    Masks follow the blown areas with soft edges, so there are no halos and no dark-bracket
    noise or colour on walls and floors. Returns linear light."""
    frames = sorted(frames, key=lambda f: -float(f.mean()))
    h, w = frames[0].shape[:2]
    sw = 800; sh = int(round(sw * h / w))
    sm = [cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) for f in frames]
    lin_s = [_srgb_lin(f) for f in sm]
    scale = [1.0]
    for k in range(len(sm) - 1):
        va, vb = sm[k].max(2), sm[k + 1].max(2)
        m = (va < 0.9) & (va > 0.15) & (vb > 0.04)
        r = float(np.median(lin_s[k].mean(2)[m] / np.maximum(lin_s[k + 1].mean(2)[m], 1e-5))) if m.sum() > 200 else 3.0
        scale.append(scale[-1] * max(r, 1.0))
    sig = w / 600.0
    ker = np.ones((int(sig * 3) | 1, int(sig * 3) | 1), np.uint8)
    out = _srgb_lin(frames[0])
    clipped = frames[0].max(2)
    for k in range(1, len(frames)):
        # soft luminosity mask (like an editor's): wide, gradual hand-off, so big bright walls
        # don't get patches where one photo meets the next
        cs = cv2.resize(clipped.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        mx = cv2.dilate(cs, np.ones((5, 5), np.uint8))
        ms = np.clip((cv2.GaussianBlur(mx, (0, 0), w / 4 / 120) - 0.70) / 0.22, 0, 1)
        m = cv2.resize(ms, (w, h), interpolation=cv2.INTER_LINEAR)
        m = np.maximum(m, np.clip((clipped - 0.88) / 0.06, 0, 1))
        del cs, mx, ms
        nxt = _srgb_lin(frames[k]) * scale[k]
        out = out * (1 - m[..., None]) + nxt * m[..., None]
        # what is still blown after this step: blown in this darker frame too
        clipped = np.where(m > 0.5, frames[k].max(2), np.minimum(clipped, 0.5))
        del nxt
    return out, scale

def _to_display(lin, fused_like_median=0.36):
    """Global exposure + highlight shoulder -> display (sRGB-like) values. The shoulder is
    set from the brightest real surfaces (bright doors, lit hallways), so they roll off
    gently and keep their detail instead of clipping to flat white."""
    s = cv2.resize(lin, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).mean(2)
    med = float(np.median(s))
    k = (fused_like_median ** 2.2) / max(med, 1e-6)
    W = float(np.clip(np.percentile(s * k, 99.8) * 1.15, 1.2, 12.0))
    gain = 1 + 1 / W  # keeps mid-tones where they were
    out = np.empty_like(lin)
    for y0 in range(0, lin.shape[0], 512):
        x = lin[y0:y0 + 512] * k
        Y = np.maximum(x.mean(2), 1e-7)
        Yt = Y * (1 + Y / (W * W)) / (1 + Y) * gain
        # soft knee above 0.85 instead of a hard clip at 1.0
        Yt = np.where(Yt > 0.85, 0.85 + 0.15 * (1 - np.exp(-(Yt - 0.85) / 0.15)), Yt)
        x = x * (Yt / Y)[..., None]
        out[y0:y0 + 512] = np.clip(_srgb_gamma(np.clip(x, 0, 1)), 0, 1)
    return out.astype(np.float32)


# ------------------------------------------------------------------ finish --

def _gf(I, p, r, eps):
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    bf = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mI, mp = bf(I), bf(p)
    a = (bf(I * p) - mI * mp) / (bf(I * I) - mI * mI + eps)
    b = mp - a * mI
    return bf(a) * I + bf(b)


def _whites(img, lum_q=60):
    s = cv2.resize(img, None, fx=0.15, fy=0.15, interpolation=cv2.INTER_AREA)
    l = s.mean(2)
    sat = s.max(2) - s.min(2)
    cand = (l > np.percentile(l, lum_q)) & (l < np.percentile(l, 99.5))
    if cand.sum() < 50:
        cand = l > np.percentile(l, 50)
    m = cand & (sat <= np.percentile(sat[cand], 50))
    return s, m


def _lens(img, k1, k2=None):
    if isinstance(k1, lenscorr.LensProfile):  # lens-database profile (distortion + colour fringes)
        return k1.undistort(img)
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    R = np.hypot(cx, cy)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx - cx) / R
    y = (yy - cy) / R
    del xx, yy
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2
    del r2
    # Zoom just enough that EVERY border pixel samples inside the photo. (Matching only the
    # corners leaves the middle of each edge reaching past the frame, which BORDER_REFLECT then
    # fills with a mirror copy: the "folded" cabinet/floor at the bottom edge.)
    bx = np.concatenate([np.linspace(-cx, cx, 64), np.full(64, cx), np.linspace(-cx, cx, 64), np.full(64, -cx)]) / R
    by = np.concatenate([np.full(64, -cy), np.linspace(-cy, cy, 64), np.full(64, cy), np.linspace(-cy, cy, 64)]) / R
    rb = bx * bx + by * by
    sc = 1 / float(np.max(1 + k1 * rb + k2 * rb * rb))
    mx = (x * f * sc * R + cx).astype(np.float32)
    my = (y * f * sc * R + cy).astype(np.float32)
    del x, y, f
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _white_balance(img, target=(1.0, 0.993, 0.975), stats_from=None):
    s, m = _whites(img if stats_from is None else stats_from, lum_q=45)
    ref = s[m].mean(0)
    g = ref.mean() / np.maximum(ref, 1e-4) * np.array(target)
    g = (g / g.max()).astype(np.float32)
    _white_balance.last_gain = g
    return img * g[None, None, :]


def _tone(img, white_target=0.835):
    s = cv2.resize(img, None, fx=0.15, fy=0.15, interpolation=cv2.INTER_AREA)
    bp = float(np.percentile(s.mean(2), 0.2)) * 0.9
    img = np.clip((img - bp) / (1 - bp), 0, 1)
    s, m = _whites(img)
    Lw = float(np.median(s.mean(2)[m]))
    k = float(np.clip((white_target ** 2.2) / max(Lw ** 2.2, 1e-4), 0.7, 8.0))
    Y = np.maximum(img.mean(2), 1e-4)
    h, w = Y.shape
    lg = np.log(Y)
    small = cv2.resize(lg, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    base = cv2.resize(_gf(small, small, 16, 0.01), (w, h), interpolation=cv2.INTER_LINEAR)
    base = _gf(lg.astype(np.float32), base.astype(np.float32), 6, 0.004)
    detail = lg - base
    B = np.exp(base)
    del base
    wm = np.clip((B - 1.6 * Lw) / (0.5 * Lw), 0, 1)  # windows / lights get much less gain
    lin = (B ** 2.2) * np.power(k, 1 - 0.85 * wm)
    del wm, B
    sh, sp = 0.62, 1.6  # filmic shoulder keeps window views from blowing out
    lin = np.where(lin > sh, sh + (1 - sh) * (1 - np.exp(-(lin - sh) / sp)), lin)
    Yn = np.power(lin, 1 / 2.2) * np.exp(detail)
    out = img * (Yn / Y)[..., None]
    return np.clip(out, 0, 1)


def _color(img, chroma_k=0.88):
    Y = img.mean(2, keepdims=True)
    c = img - Y
    mag = np.abs(c).max(2, keepdims=True)
    out = Y + c * (chroma_k / (1 + 1.2 * mag))  # tame strong casts (orange floors) more
    del c, mag
    sat = out.max(2, keepdims=True) - out.min(2, keepdims=True)
    w = np.clip((Y - 0.58) / 0.15, 0, 1) * np.clip((0.16 - sat) / 0.08, 0, 1)
    w = cv2.GaussianBlur(w[..., 0], (0, 0), 25)[..., None]
    neutral = Y * np.array([1.0, 0.993, 0.975], np.float32)
    return np.clip(out * (1 - 0.7 * w) + neutral * (0.7 * w), 0, 1)


def _clean(img, strip=512):
    """Smooth walls and ceilings: remove fine grain (noise from the dark brackets) where the
    surface is flat; real edges, wood grain and texture are kept."""
    h, w = img.shape[:2]
    sc = w / 6000.0
    out = np.empty_like(img)
    pad = 16
    for y0 in range(0, h, strip):
        a, b = max(0, y0 - pad), min(h, y0 + strip + pad)
        blk = img[a:b]
        Y = blk.mean(2)
        base = cv2.bilateralFilter(Y.astype(np.float32), int(max(5, 9 * sc)) | 1, 0.03, 4 * sc + 1)
        d = Y - base
        # soft coring: small wiggles (grain) are removed, larger detail stays
        d2 = np.sign(d) * np.maximum(np.abs(d) - 0.006, 0) * np.clip(np.abs(d) / 0.02, 0, 1)
        # walls and ceilings only; floors and furniture keep their full grain
        res = np.clip(blk + ((d2 - d) * np.clip((base - 0.55) / 0.15, 0, 1))[..., None], 0, 1)
        out[y0:y0 + strip] = res[y0 - a:y0 - a + min(strip, h - y0)]
    return out


def _brighten(img, lo=76.0, target=78.0):
    """Rooms that come out darker than the HSH look (median below ~76 L*) get a gentle lift."""
    s = cv2.resize(np.clip(img, 0, 1), None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).astype(np.float32)
    med = float(np.median(cv2.cvtColor(s, cv2.COLOR_RGB2LAB)[..., 0]))
    if med >= lo:
        return img
    m = med / 100.0
    t = target / 100.0
    g = float(np.clip(np.log(t ** 2.4) / np.log(max(m ** 2.4, 1e-4)), 0.75, 1.0))  # gamma in linear-ish space
    Y = np.maximum(img.mean(2), 1e-5)
    Yn = np.power(Y, g)
    return np.clip(img * (Yn / Y)[..., None], 0, 1)


def _sharpen(img, amt=0.40, sigma=1.0, lc=0.0):
    Y = img.mean(2)
    fine = Y - cv2.GaussianBlur(Y, (0, 0), sigma)
    # sharpen real edges; leave flat walls/ceilings smooth
    gx = cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 1.2), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 1.2), cv2.CV_32F, 0, 1)
    gm = np.hypot(gx, gy)
    # sharpen texture and soft edges; very strong edges (door frames against bright rooms) get
    # little, so they don't grow dark outlines
    edge = np.clip((gm - 0.03) / 0.08, 0, 1) * np.clip((0.9 - gm) / 0.5, 0.15, 1)
    del gx, gy
    h, w = Y.shape
    ys = cv2.resize(Y, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    base = cv2.resize(cv2.GaussianBlur(ys, (0, 0), w / 4 * 0.01), (w, h))
    return np.clip(img + (amt * fine * edge + lc * (Y - base))[..., None], 0, 1)


_VERT_TOPBIAS = float(os.environ.get('HSH_VERT_TOPBIAS', '0.15'))
_VERT_MINKEEP = float(os.environ.get('HSH_VERT_MINKEEP', '0.92'))   # verticals may crop at most 15% of the width


def _verticals(img, max_deg=12, lines_from=None, top_bias=0.5):
    """Level vertical lines. Returns (image, 3x3 warp or None)."""
    h, w = img.shape[:2]
    sc = 1500 / w
    src_ = img if lines_from is None else lines_from
    g = cv2.cvtColor((np.clip(cv2.resize(src_, (1500, int(round(h * sc))), interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8),
                     cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(g)[0]
    if lines is None:
        return img, None
    L = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        ln = np.hypot(dx, dy)
        if ln < g.shape[0] * 0.06:
            continue
        ang = (np.degrees(np.arctan2(dx, dy)) + 90) % 180 - 90
        if abs(ang) <= max_deg:
            L.append((x1 / sc, y1 / sc, x2 / sc, y2 / sc, ln))
    if len(L) < 6:
        return img, None
    L = np.array(L)
    cx, cy = w / 2, h / 2
    p1 = np.stack([L[:, 0] - cx, L[:, 1] - cy, np.ones(len(L))], 1)
    p2 = np.stack([L[:, 2] - cx, L[:, 3] - cy, np.ones(len(L))], 1)
    ln = np.cross(p1, p2)
    ln /= np.linalg.norm(ln[:, :2], axis=1, keepdims=True)
    wts = L[:, 4]
    vp = None
    for _ in range(5):
        _, _, vt = np.linalg.svd(ln * wts[:, None])
        vp = vt[-1]
        r = np.abs(ln @ vp) / max(np.linalg.norm(vp[:2]), 1e-9)
        wts = L[:, 4] / (1 + (r / (np.median(r) + 1e-9)) ** 2)
    if abs(vp[2]) < 1e-9:
        return img, None
    vx, vy = vp[0] / vp[2], vp[1] / vp[2]
    if abs(vy) < h * 1.2:
        return img, None
    if vy < 0:
        vx, vy = -vx, -vy
    th0 = np.arctan2(vx, vy)
    _wlog(f'verticals: vanishing point ({vx:.0f}, {vy:.0f}) -> roll {np.degrees(th0):.1f} deg')
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])

    def _fit(alpha):
        # alpha < 1: partial correction (like Upright at less than 100%), so a photo shot
        # pointing up hard isn't cropped to a small part of the house
        th = th0 * alpha
        Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        d = (np.array([[np.cos(th0), -np.sin(th0), 0], [np.sin(th0), np.cos(th0), 0], [0, 0, 1]]) @ np.array([vx, vy, 1.0]))[1]
        P = np.array([[1, 0, 0], [0, 1, 0], [0, -alpha / d, 1]])
        H = np.linalg.inv(T) @ P @ Rm @ T
        c2 = H @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
        c2 = (c2[:2] / c2[2]).T
        x0, x1 = max(c2[0, 0], c2[3, 0]), min(c2[1, 0], c2[2, 0])
        y0, y1 = max(c2[0, 1], c2[1, 1]), min(c2[2, 1], c2[3, 1])
        cw, ch = x1 - x0, y1 - y0
        if cw <= 0 or ch <= 0:
            return None
        if cw / ch > w / h:
            nw = ch * w / h
            x0 += (cw - nw) / 2
            cw = nw
        else:
            nh = cw * h / w
            # exteriors keep the roof and crop the ground (like Raj); rooms stay centred
            y0 += (ch - nh) * top_bias
            ch = nh
        return H, x0, y0, cw, ch

    fit = None
    for alpha in (1.0, 0.85, 0.7, 0.55, 0.4):
        fit = _fit(alpha)
        if fit is not None and fit[3] >= w * _VERT_MINKEEP:
            if alpha < 1:
                _wlog(f'verticals: {int(alpha * 100)}% correction (full correction would crop to {100 * _fit(1.0)[3] / w if _fit(1.0) else 0:.0f}% width)')
            break
        fit = None
    if fit is None:
        return img, None
    H, x0, y0, cw, ch = fit
    S = np.array([[w / cw, 0, -x0 * w / cw], [0, h / ch, -y0 * h / ch], [0, 0, 1]])
    Mw = S @ H
    out = cv2.warpPerspective(img, Mw, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1), Mw


# Lens distortion measured for the Lumix S1 + its 14mm-wide zoom against an HSH reference.
_LENS_PROFILES = {'DC-S1': (-0.1116, 0.0131, 14.0)}


def _lens_params(model, focal, info=None):
    """Lens fix for a photo: the lens-database profile for its camera + lens when there is one,
    else the built-in Panasonic S1 measurement (older behaviour)."""
    dbp = lenscorr.profile_for(info) if info else None
    if dbp is not None and (dbp.dist or dbp.tca):
        return (dbp,)
    if dbp is not None:          # lens known, but no distortion data for it: nothing to fix
        return None
    prof = _LENS_PROFILES.get(model)
    if not (prof and focal):
        return None
    k1, k2, f0 = prof
    kf = (f0 / max(focal, 1.0)) ** 2
    return k1 * kf, k2 * kf


def _finish(fused, model='', focal=None, info=None):
    """Returns (finished image, geometry function to apply the same lens/level fix elsewhere)."""
    img = fused
    lp = _lens_params(model, focal, info)
    if lp:
        img = _lens(img, *lp)
    img = _white_balance(img)
    img = _tone(img)
    img = _white_balance(img)
    img = _color(img)
    img = _brighten(img)
    img = _clean(img)
    img = _sharpen(img)
    img, Mw = _verticals(img)

    def geometry(other):
        o = _lens(other, *lp) if lp else other
        if Mw is not None:
            o = cv2.warpPerspective(o, Mw, (o.shape[1], o.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return o
    return img, geometry



# ------------------------------------------------------- window recovery --
# Windows and open doors are blown out in the brightest bracket. Where the darkest
# bracket still shows the view (foliage, sky, trees), that view is toned on its own
# and placed back. White frames, sills, walls and patios keep the main edit.

def _srgb_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _window_regions(bright, dark_lin):
    h, w = bright.shape[:2]
    sc = 800 / w
    b = cv2.resize(bright, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    dl = cv2.resize(dark_lin.mean(2), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
    rel = dl / max(float(np.median(dl)), 1e-5)
    m = ((b > 0.93) & (rel > 3.0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    lg = np.log(np.maximum(dl, 1e-5))
    tex = np.abs(lg - cv2.GaussianBlur(lg, (0, 0), 2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        comp = lab == i
        # skip small highlights (lamps) and smooth sunlit plaster (ceilings, walls)
        if st[i, cv2.CC_STAT_AREA] >= b.size * 0.003 and float(np.median(tex[comp])) > 0.05:
            keep[comp] = 1
    return keep


def _window_pixels(bright, dark_lin, keep):
    h, w = bright.shape[:2]
    reg = cv2.resize(cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32), (w, h),
                     interpolation=cv2.INTER_LINEAR)
    blown = np.clip((bright - 0.90) / 0.07, 0, 1)
    dl = np.log(np.maximum(dark_lin.mean(2), 1e-5))
    sig = w / 1000.0
    tex = cv2.GaussianBlur(np.abs(dl - cv2.GaussianBlur(dl, (0, 0), 2 * sig)), (0, 0), 4 * sig)
    del dl
    m = reg * blown * np.clip((tex - 0.02) / 0.04, 0, 1)
    return np.clip(cv2.GaussianBlur(m, (0, 0), 1.2 * sig) * 1.3, 0, 1)


def _window_view(dark_lin, keep, hi=0.78, lc=0.22, sat=1.45):
    s = cv2.resize(dark_lin, (keep.shape[1], keep.shape[0]), interpolation=cv2.INTER_AREA)
    Y = s.mean(2)[keep > 0]
    p = float(np.percentile(Y, 92)) if Y.size else 0.1
    x = dark_lin * (hi / max(p, 1e-5))
    Yx = np.maximum(x.mean(2), 1e-6)
    Yt = Yx * (1 + Yx / 1.6 ** 2) / (1 + Yx) * 1.35
    x = x * (np.minimum(Yt, 1.0) / Yx)[..., None]
    del Yx, Yt
    out = np.clip(_srgb_gamma(np.clip(x, 0, 1)), 0, 1).astype(np.float32)
    del x
    Yo = out.mean(2)
    base = cv2.GaussianBlur(Yo, (0, 0), out.shape[1] * 0.006)
    out = np.clip(out + (lc * (Yo - base))[..., None], 0, 1)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    # foliage: richer, deeper natural green (yellow-green pushed toward leaf green)
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    g = np.clip(1 - np.abs(hue - 120) / 45, 0, 1)
    lab[..., 1:] *= (1 + (sat - 1) * (0.5 + 0.5 * g))[..., None]
    lab[..., 0] -= 4 * g * np.clip((lab[..., 0] - 30) / 30, 0, 1)
    lab[..., 2] -= 3 * g
    # shade outdoors reads blue next to warm room light: white fences / walls back to white,
    # skies keep a soft blue
    bl = lab[..., 2] < 0
    lab[..., 2] = np.where(bl, lab[..., 2] * 0.45, lab[..., 2])
    lab[..., 1] = np.where(bl, lab[..., 1] * 0.6, lab[..., 1])
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


def _window_openings(keep, dark_lin, full_shape):
    """The whole opening around each blown window: inside its bounding box, every
    pixel lit by daylight (clearly brighter than the room in the darkest bracket)."""
    sc_h, sc_w = keep.shape
    dl = cv2.resize(dark_lin.mean(2), (sc_w, sc_h), interpolation=cv2.INTER_AREA)
    rel = dl / max(float(np.median(dl)), 1e-5)
    out = np.zeros(keep.shape, np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats(keep)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        p = max(2, int(0.04 * max(w, h)))
        y0, y1, x0, x1 = max(0, y - p), min(sc_h, y + h + p), max(0, x - p), min(sc_w, x + w + p)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], np.clip((rel[y0:y1, x0:x1] - 1.6) / 0.8, 0, 1))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    H, W = full_shape
    reg = cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.GaussianBlur(reg, (0, 0), W / 1000.0 * 2), 0, 1)


def _recover_windows(img, geometry, bright, dark_lin):
    keep = _window_regions(bright, dark_lin)
    if keep.sum() == 0:
        return img
    reg = np.clip(geometry(_window_openings(keep, dark_lin, bright.shape)), 0, 1)
    win = geometry(_window_view(dark_lin, keep))
    sig = img.shape[1] / 1000.0
    labw = cv2.cvtColor(win, cv2.COLOR_RGB2LAB)
    Lw = labw[..., 0]
    Cw = np.hypot(labw[..., 1], labw[..., 2])
    hue = np.degrees(np.arctan2(labw[..., 2], labw[..., 1]))
    del labw
    lg = Lw / 100.0
    tex = cv2.GaussianBlur(np.abs(lg - cv2.GaussianBlur(lg, (0, 0), 2 * sig)), (0, 0), 3 * sig)
    # the view = leaf greens, bright sky, or strongly coloured things; anything near-neutral
    # (white frames and doors in shade, patios, thresholds, walls) keeps the main edit
    green = np.clip(1 - np.abs(hue - 125) / 45, 0, 1)
    sky = np.clip(1 - np.abs(hue + 95) / 35, 0, 1) * np.clip((Lw - 70) / 8, 0, 1)
    colour = np.maximum(np.maximum(green, sky) * np.clip((Cw - 8) / 4, 0, 1), np.clip((Cw - 16) / 5, 0, 1))
    dark = np.clip((42 - Lw) / 10, 0, 1) * np.clip((tex - 0.02) / 0.03, 0, 1) * green * np.clip((Cw - 2) / 3, 0, 1)
    view = np.clip(cv2.GaussianBlur(np.maximum(colour, dark), (0, 0), 1.5 * sig) * 1.5, 0, 1)
    del hue, tex, green, sky, colour, dark, Cw
    Lf = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    m = reg * view * np.clip((Lf - Lw + 3) / 8, 0, 1)
    del Lf, Lw, view, reg
    return np.clip(img * (1 - m[..., None]) + win * m[..., None], 0, 1)


def _window_tint(img, geometry, bright, strip=512):
    """Window panes (blown in the brightest bracket): no blue/purple cast on the view.
    Shade outside reads blue-violet next to warm room light; real greens and soft sky stay."""
    m = cv2.GaussianBlur(np.clip((bright - 0.92) / 0.06, 0, 1).astype(np.float32), (0, 0), 3)
    m = np.clip(geometry(m), 0, 1)
    out = img.copy()
    for y0 in range(0, img.shape[0], strip):
        mm = m[y0:y0 + strip]
        if mm.max() < 0.02:
            continue
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        a, b = lab[..., 1], lab[..., 2]
        cool = b < 0
        nb = np.where(cool, b * 0.4, b)
        na = np.where(cool & (a > 0), a * 0.2, a)  # violet -> neutral
        Cw = np.hypot(a, b)
        na = np.where((a < 0) & (b < 4) & (Cw < 22), na * 0.35, na)  # cyan -> neutral (greens keep b > 0)
        lab[..., 1] = a + (na - a) * mm
        lab[..., 2] = b + (nb - b) * mm
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _deflare(img, strip=512):
    """Remove soft lens-flare spots (ghost reflections of bright windows) from plain walls and
    ceilings: small, round, soft, slightly brighter blobs on an otherwise flat surface."""
    h, w = img.shape[:2]
    sw = 600
    sh = int(round(sw * h / w))
    s = cv2.resize(np.clip(img, 0, 1), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    bg = cv2.medianBlur(np.clip(L * 2.55, 0, 255).astype(np.uint8), 31).astype(np.float32) / 2.55
    res = cv2.GaussianBlur(L, (0, 0), 2) - bg
    tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5)), (0, 0), 4)
    gx = cv2.Sobel(cv2.GaussianBlur(L, (0, 0), 2), cv2.CV_32F, 1, 0); gy = cv2.Sobel(cv2.GaussianBlur(L, (0, 0), 2), cv2.CV_32F, 0, 1)
    edges = cv2.dilate((np.hypot(gx, gy) > 12).astype(np.uint8), np.ones((5, 5), np.uint8))
    cand = ((res > 1.5) & (res < 14) & (bg > 60) & (tex < 1.2)).astype(np.uint8)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(cand)
    mask = np.zeros((sh, sw), np.float32)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if not (25 <= area <= 0.004 * sw * sh) or not (0.5 < bw / max(bh, 1) < 2.0) or area < 0.55 * bw * bh * 0.785:
            continue
        comp = lbl == i
        if edges[comp].mean() > 0.15:  # sits on real edges (outlet, frame) -> not a flare
            continue
        mask[comp] = 1
    if mask.max() == 0:
        return img
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5), np.uint8)), (0, 0), 3)
    dl = cv2.resize(-(res * mask), (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    # also pull the spot's tint back to the surrounding wall colour
    ab_bg = cv2.GaussianBlur(lab[..., 1:] * (1 - mask[..., None]), (0, 0), 12) / np.maximum(cv2.GaussianBlur(1 - mask, (0, 0), 12), 1e-3)[..., None]
    dab = cv2.resize((ab_bg - lab[..., 1:]) * mask[..., None], (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    for y0 in range(0, h, strip):
        if m[y0:y0 + strip].max() < 0.01:
            continue
        l2 = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        l2[..., 0] += dl[y0:y0 + strip]
        l2[..., 1:] += dab[y0:y0 + strip]
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(l2, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _white_surfaces(img, strip=512):
    """White doors, trim and walls lit by warm bulbs read cream/yellow: bring bright, weakly
    coloured warm surfaces back to clean white (real wood, beige tile etc. are more coloured)."""
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a))
        cm = 24 + 16 * np.clip((L - 74) / 10, 0, 1)
        w = (np.clip((L - 70) / 8, 0, 1) * np.clip((cm - C) / 6, 0, 1)
             * np.clip(1 - np.abs(hue - 80) / 70, 0, 1))
        cool = (np.clip((L - 66) / 8, 0, 1) * np.clip((14 - C) / 4, 0, 1)
                * np.clip(1 - np.abs(hue + 95) / 50, 0, 1))
        f = 1 - np.maximum(0.88 * w, 0.95 * cool)
        lab[..., 1] = a * f
        lab[..., 2] = b * f
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _wall_marks(img, strip=512):
    """On white walls: warm/brown marks and smudges go neutral, and small dark fixtures
    (hinges, outlets' screws, handles) lose the orange cast from warm bulbs."""
    h, w = img.shape[:2]
    Lf = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    small = cv2.resize(Lf, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    surround = cv2.resize(cv2.dilate(cv2.GaussianBlur(small, (0, 0), 6), np.ones((9, 9), np.uint8)), (w, h),
                          interpolation=cv2.INTER_LINEAR)
    del Lf, small
    out = np.empty_like(img)
    for y0 in range(0, h, strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(a, b)
        sb = np.clip((surround[y0:y0 + strip] - 74) / 6, 0, 1)  # sits on/next to a white wall
        smudge = sb * np.clip((L - 45) / 10, 0, 1) * np.clip((36 - C) / 6, 0, 1)
        fixture = sb * np.clip((50 - L) / 8, 0, 1)
        f = 1 - np.maximum(0.85 * smudge, 0.8 * fixture)
        lab[..., 1] = a * f
        lab[..., 2] = b * f
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    del surround
    return out


def _soft_contrast(img, strip=512):
    """HSH look (measured from HSH/AutoHDR finals): whites sit around 80-85 L* with their
    shading kept instead of washing out to paper-white; dark floors a bit lighter."""
    xs = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 100], np.float32)
    ys = np.array([0.0, 9.7, 19.7, 29.8, 40.0, 49.3, 62.1, 72.8, 79.0, 81.3, 84.2, 87.8, 93.7], np.float32)  # fitted to HSH finals
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.interp(lab[..., 0], xs, ys)
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _floor_reflections(img, strip=512):
    """Sky reflected in glossy floors shows as a bright blue patch: give it the floor's own
    colour and pull its brightness most of the way down to the floor around it."""
    h, w = img.shape[:2]
    sw = 600; sh = int(round(sw * h / w))
    lab = cv2.cvtColor(cv2.resize(np.clip(img, 0, 1), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(b, a)); C = np.hypot(a, b)
    wood = (np.clip(1 - np.abs(hue - 60) / 40, 0, 1) * np.clip((C - 3) / 4, 0, 1) * (L > 15) * (L < 75)).astype(np.float32)
    near = cv2.GaussianBlur(cv2.dilate(wood, np.ones((121, 121), np.uint8)), (0, 0), 8)
    ref = cv2.GaussianBlur(lab * wood[..., None], (0, 0), 60) / np.maximum(cv2.GaussianBlur(wood, (0, 0), 60), 1e-4)[..., None]
    # inside the floor: wood all around (a patch on a wall, window or mirror has little wood around it)
    dens = cv2.GaussianBlur(((L > 12) & (L < 60)).astype(np.float32), (0, 0), 25)
    # floor on both sides (left/right) of the spot: a reflection streak, not a mark on the wall
    sides = cv2.blur(((L > 12) & (L < 60)).astype(np.float32), (61, 3))
    dens = np.minimum(dens, sides + 0.1)
    cool = np.clip((ref[..., 2] - b - 13) / 6, 0, 1) * np.clip((near - 0.5) / 0.3, 0, 1) * np.clip((dens - 0.17) / 0.06, 0, 1)
    # lower part of the photo only (floors), not windows/skies
    yy = np.linspace(0, 1, sh)[:, None]
    cool = cool * np.clip((yy - 0.55) / 0.08, 0, 1)
    cool = np.clip(cv2.GaussianBlur(cv2.dilate(cool.astype(np.float32), np.ones((7, 7), np.uint8)), (0, 0), 4) * 1.3, 0, 1)
    if cool.max() < 0.05:
        return img
    target_L = L - 0.45 * np.maximum(L - ref[..., 0], 0)
    d = np.dstack([target_L - L, ref[..., 1] - a, ref[..., 2] - b]) * cool[..., None]
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    for y0 in range(0, h, strip):
        l2 = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        l2 += d[y0:y0 + strip]
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(l2, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _flare_tint(img, geometry, bright, strip=512):
    """Lens-flare ghosts and daylight spill show as blue/violet blobs on white walls, ceilings
    and mirrors. Outside the windows themselves, bright surfaces lose that cool tint."""
    win = (bright > 0.92).astype(np.uint8)
    win = cv2.dilate(cv2.resize(win, (bright.shape[1] // 8, bright.shape[0] // 8), interpolation=cv2.INTER_NEAREST),
                     np.ones((5, 5), np.uint8)).astype(np.float32)
    win = cv2.resize(cv2.GaussianBlur(win, (0, 0), 2), (bright.shape[1], bright.shape[0]), interpolation=cv2.INTER_LINEAR)
    win = np.clip(geometry(win), 0, 1)
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a))
        cool = (np.clip((L - 62) / 10, 0, 1) * np.clip((26 - C) / 6, 0, 1)
                * np.clip(1 - np.abs(hue + 85) / 55, 0, 1) * (1 - win[y0:y0 + strip]))
        f = 1 - 0.9 * cool
        lab[..., 1] = a * f
        lab[..., 2] = b * f
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _highlight_detail(img, amount=1.4, strip=512):
    """White doors, trim and panelled walls flatten out near white: bring back their shading
    (panel mouldings, wall grooves) with local contrast in the bright tones only. The base is
    edge-aware, so dark objects on white walls (faucets, hinges, towel rings) get no halo."""
    h, w = img.shape[:2]
    Lfull = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    small = cv2.resize(Lfull, (w // 4, h // 4), interpolation=cv2.INTER_AREA) / 100.0
    base = _gf(small.astype(np.float32), small.astype(np.float32), 6, 0.0015) * 100.0
    base = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    # no boost next to strong edges (dark fixtures against white)
    ge = cv2.resize(cv2.dilate((np.abs(small - cv2.GaussianBlur(small, (0, 0), 2)) > 0.06).astype(np.uint8),
                               np.ones((5, 5), np.uint8)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    del small
    out = np.empty_like(img)
    for y0 in range(0, h, strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        d = np.clip(cv2.GaussianBlur(L, (0, 0), 2.5) - base[y0:y0 + strip], -8, 8)
        wgt = np.clip((base[y0:y0 + strip] - 65) / 10, 0, 1) * (1 - ge[y0:y0 + strip])
        lab[..., 0] = np.clip(L + amount * d * wgt, 0, 100)
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    del Lfull, base, ge
    return out


def _floor_clarity(img, amount=0.9, strip=512):
    """Crisp wood grain on floors and furniture (mid/dark tones): local contrast at grain
    scale, so floors read sharp instead of smeared by soft reflections."""
    h, w = img.shape[:2]
    out = np.empty_like(img)
    pad = 32
    sig = max(2.0, w / 6000 * 8)
    for y0 in range(0, h, strip):
        a, b = max(0, y0 - pad), min(h, y0 + strip + pad)
        lab = cv2.cvtColor(np.clip(img[a:b], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        base = cv2.GaussianBlur(L, (0, 0), sig)
        d = np.clip(L - base, -6, 6)
        wgt = np.clip((base - 18) / 10, 0, 1) * np.clip((72 - base) / 10, 0, 1)
        # glossy reflections on dark floors: soften the brightest streaks toward the floor tone
        flo = cv2.GaussianBlur(L, (0, 0), sig * 12)
        over = np.maximum(cv2.GaussianBlur(base, (0, 0), sig) - (flo + 8), 0) * np.clip((72 - flo) / 15, 0, 1)
        L = L - 0.8 * over
        lab[..., 0] = np.clip(L + amount * d * wgt, 0, 100)
        res = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        out[y0:y0 + strip] = res[y0 - a:y0 - a + min(strip, h - y0)]
    return out


def _radiance_detail(lin):
    """Shading of bright surfaces (door panels, mouldings, wall grooves) measured in the true
    scene light, before any tone step squeezes the highlights. Half resolution, log scale."""
    h, w = lin.shape[:2]
    Y = cv2.resize(lin.mean(2), (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
    lg = np.log(np.maximum(Y, 1e-5))
    base = cv2.GaussianBlur(lg, (0, 0), max(3.0, w / 2 / 400))
    d = np.clip(lg - base, -0.25, 0.25)
    d = cv2.GaussianBlur(d, (0, 0), 1.0)  # panel/groove scale, not noise
    return d.astype(np.float32)


def _apply_highlight_detail(img, geometry, d, strength=22.0, strip=512):
    """Put that shading back into the bright, washed-out areas of the finished photo."""
    h, w = img.shape[:2]
    dd = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
    dd = geometry(dd)
    out = np.empty_like(img)
    for y0 in range(0, h, strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        Lb = cv2.GaussianBlur(L, (0, 0), 4)
        # only where the photo is bright and has lost its own shading
        own = np.abs(L - Lb)
        wgt = np.clip((Lb - 76) / 6, 0, 1) * np.clip((3.0 - own) / 2.0, 0, 1)
        lab[..., 0] = np.clip(L + strength * dd[y0:y0 + strip] * wgt, 0, 100)
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _wood(img, chroma=0.85, dl=9.0, lift=24.0, strip=512):
    """Natural oak: light boards a touch richer (not pale), honey-oak doors opened up.
    Worked out on a smoothed copy so whole surfaces shift evenly and grain is kept;
    dark low-colour woods (walnut vanities) are left as they are."""
    h, w = img.shape[:2]
    sm = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), 2)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    m = np.clip(1 - np.abs(hue - 72) / 22, 0, 1) * np.clip((C - 10) / 6, 0, 1) * np.clip((L - 15) / 10, 0, 1)
    dL = -dl * np.clip((L - 62) / 14, 0, 1) + lift * np.clip((52 - L) / 22, 0, 1) * np.clip((C - 15) / 4, 0, 1)
    # floors: soften big reflection streaks (large-scale light/dark) by 40%, grain untouched
    mf = np.clip(1 - np.abs(hue - 70) / 35, 0, 1) * np.clip((C - 8) / 5, 0, 1) * np.clip((L - 20) / 10, 0, 1) * np.clip((70 - L) / 10, 0, 1)
    mf = cv2.GaussianBlur(mf, (0, 0), 4)
    Llo = cv2.GaussianBlur(L, (0, 0), 6)
    Lref = cv2.GaussianBlur(L * mf, (0, 0), 60) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 60), 1e-3)
    fl = np.clip((mf - 0.3) / 0.4, 0, 1)
    # glare = brighter AND washed-out (less coloured) than the rest of the floor; an evenly light
    # oak floor is left alone
    Clo = cv2.GaussianBlur(C, (0, 0), 6)
    Cref = cv2.GaussianBlur(C * mf, (0, 0), 60) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 60), 1e-3)
    washed = np.clip((Cref - Clo - 0.5) / 3, 0, 1)
    glare = np.maximum(Llo - Lref, 0) * washed
    dL = cv2.GaussianBlur(m * dL, (0, 0), 3) - 0.6 * glare * fl
    # glare washes the wood colour out: give it back where we darken
    fc_glare = 1 + np.clip(glare / 15, 0, 1) * 0.35 * fl
    fc = cv2.GaussianBlur((1 + (chroma - 1) * m) * fc_glare, (0, 0), 3)
    dL = cv2.resize(dL, (w, h), interpolation=cv2.INTER_LINEAR)
    fc = cv2.resize(fc, (w, h), interpolation=cv2.INTER_LINEAR)
    del sm, lab, L, a, b, C, hue, m
    out = np.empty_like(img, dtype=np.float32)
    for y0 in range(0, h, strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.clip(lab[..., 0] + dL[y0:y0 + strip], 0, 100)
        lab[..., 1] *= fc[y0:y0 + strip]
        lab[..., 2] *= fc[y0:y0 + strip]
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


# ------------------------------------------------------------------ public --


# ------------------------------------------------------------- exteriors --
# Outdoors the brackets are only 1-2 stops apart and the sky is the brightest thing in the
# frame. Interior tricks (local tone, window recovery, neutralising cool/warm whites) wash
# the sky out and draw halos around palms and roofs, so exteriors get their own path:
# per-pixel merge + global tone curve (no halos), true colour, blue sky.

INTERIOR_V2 = True
DEBUG_WIN = False
# window diagnostics: set HSH_WINDOW_DIAG=1 (e.g. in Railway variables) to log detection,
# mask coverage, selected exposure and sky detection for every interior photo
WINDOW_DIAG = os.environ.get('HSH_WINDOW_DIAG') == '1'
_wlog_ = logging.getLogger('hsh.windows')


def _wlog(msg):
    if WINDOW_DIAG or DEBUG_WIN:
        _wlog_.info(msg)
        print('[windows] ' + msg, flush=True)


def _is_exterior(items):
    e = items[0].get('exposure') or 0
    return 0 < e < 0.02


_GHOST = [float(x) for x in os.environ.get('HSH_GHOST', '0.45,0.012').split(',')]


def _ghost_map(sa, sb, scale_a, scale_b, full_shape):
    """Where two brackets disagree although both are well exposed, something moved between the
    shots (leaves in the wind, a person, a car). Returns a soft 0..1 map at full size, or None."""
    if _GHOST[0] <= 0:
        return None
    va, vb = sa.max(2), sb.max(2)
    la = _srgb_lin(sa).mean(2) * scale_a
    lb = _srgb_lin(sb).mean(2) * scale_b
    valid = (va < 0.88) & (va > 0.08) & (vb > 0.03) & (vb < 0.95)
    d = np.abs(np.log(la + 1e-4) - np.log(lb + 1e-4))
    mot = (valid & (d > _GHOST[0])).astype(np.uint8)
    mot = cv2.morphologyEx(mot, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop single-pixel noise
    frac = float(mot.mean())
    if frac < 0.0005:
        return None
    r = max(3, int(sa.shape[1] * _GHOST[1])) | 1
    g = cv2.dilate(mot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), r / 3)
    print(f'[merge] movement between brackets on {100 * frac:.1f}% of the photo -> taken from one bracket')
    return cv2.resize(np.clip(g * 1.5, 0, 1), (full_shape[1], full_shape[0]), interpolation=cv2.INTER_LINEAR)


def _merge_ext(frames):
    """Per-pixel HDR merge (no blurred masks -> no halos). Returns linear light."""
    frames = sorted(frames, key=lambda f: -float(f.mean()))
    if len(frames) == 1:
        sl = getattr(_merge_ext, 'single_lin', None)
        if sl is not None and sl.shape[:2] == frames[0].shape[:2]:
            _merge_ext.single_lin = None
            return sl
        return _srgb_lin(frames[0])
    sm = [cv2.resize(f, (800, int(800 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA) for f in frames]
    out = _srgb_lin(frames[0])
    clip = frames[0].max(2)
    scale = 1.0
    for k in range(1, len(frames)):
        va, vb = sm[k - 1].max(2), sm[k].max(2)
        m = (va < 0.9) & (va > 0.15) & (vb > 0.04)
        la, lb = _srgb_lin(sm[k - 1]).mean(2), _srgb_lin(sm[k]).mean(2)
        r = float(np.median(la[m] / np.maximum(lb[m], 1e-5))) if m.sum() > 200 else 3.0
        scale *= max(r, 1.0)
        # take a pixel from the darker bracket well before it is fully blown: near bulbs the
        # red channel clips first and the glow turns cyan/blue in the bright frame
        wgt = np.clip((clip - 0.62) / 0.22, 0, 1)[..., None]
        if _EXT_EDGE_PX > 0:
            # leaves / wires against a blown sky: in the bright frame their edges are washed by
            # the glare of the sky (lavender, pale fringes, wires gone). Take a thin band around
            # the blown sky from the darker frame too, like an editor masking the whole sky
            hh_, ww_ = clip.shape[:2]
            r_ = max(2, int(round(ww_ * _EXT_EDGE_PX / 6000)))
            blown_ = (clip > 0.9).astype(np.uint8)
            if blown_.mean() > 0.005:
                band_ = cv2.dilate(blown_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
                band_ = cv2.GaussianBlur(band_.astype(np.float32), (0, 0), r_ / 2)
                # only where the darker frame is not near-black (deep shade stays from the bright one)
                vb_ = frames[k].max(2)
                band_ *= np.clip((vb_ - 0.08) / 0.1, 0, 1)
                wgt = np.maximum(wgt, band_[..., None])
        gm = _ghost_map(sm[k - 1], sm[k], scale / max(r, 1.0), scale, out.shape[:2])
        if gm is not None:  # moving leaves/people: one bracket only there, never a mix of two
            # ...and the brighter one unless it is blown: the darker bracket's shadows are
            # nearly black (scaled up they came out as black blotches on grass in shade)
            g3 = gm[..., None]
            wgt = wgt * (1 - g3) + g3 * (wgt > 0.3)
        out = out * (1 - wgt) + _srgb_lin(frames[k]) * scale * wgt
        clip = np.where(wgt[..., 0] > 0.5, frames[k].max(2), np.minimum(clip, 0.4))
    return out


_EXT_Q = np.array([1, 10, 50, 90, 99], np.float32)
_EXT_TARGET = np.array([float(x) for x in os.environ.get('HSH_EXT_TARGET', '3,16,53,76,95').split(',')], np.float32)   # HSH exterior finals (L*)
_EXT_FINISH = os.environ.get('HSH_EXT_FINISH', '0') == '1'
_EXT_DEFRINGE = os.environ.get('HSH_EXT_DEFRINGE', '1') == '1'
_EXT_EDGE_PX = float(os.environ.get('HSH_EXT_EDGE_PX', '8'))   # band (px at 6000 wide) around blown sky taken from the darker frame
_EXT_POP = [float(x) for x in os.environ.get('HSH_EXT_POP', '0.08,0.10,0.2').split(',')]
_EXT_W = float(os.environ.get('HSH_EXT_W', '1.25'))


def _tone_ext(lin):
    s = cv2.resize(lin, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).mean(2)
    k = 0.20 / max(float(np.median(s)), 1e-6)
    W = float(np.clip(np.percentile(s * k, 99.7) * _EXT_W, 1.0, 16.0))
    x = lin * k
    Y = np.maximum(x.mean(2), 1e-7)
    Yt = Y * (1 + Y / (W * W)) / (1 + Y) * (1 + 1 / W)
    x = x * (Yt / Y)[..., None]
    # a channel over white must not be cut on its own (warm stucco would lose its red and turn
    # yellow-green): bring the whole pixel down so its colour is kept
    # smooth shoulder on the brightest channel (monotonic: a brighter bump never ends up darker
    # than its neighbour, so stucco texture stays even)
    mx = np.maximum(x.max(2, keepdims=True), 1e-6)
    kn = 0.80
    mxn = np.where(mx > kn, kn + (1 - kn) * (1 - np.exp(-(mx - kn) / (1 - kn))), mx)
    x = x * (mxn / mx)
    img = np.clip(_srgb_gamma(np.clip(x, 0, 1)), 0, 1).astype(np.float32)
    # L* curve towards the HSH exterior look: deep blacks, bright clean mids, no clipping
    lab = cv2.cvtColor(cv2.resize(img, None, fx=0.15, fy=0.15, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    q = np.percentile(lab[..., 0], _EXT_Q)
    tgt = 0.25 * q + 0.75 * _EXT_TARGET
    xs = np.concatenate([[0], q, [100]]); ys = np.concatenate([[0], tgt, [max(tgt[-1] + 1, 97)]])
    xs, idx = np.unique(xs, return_index=True); ys = np.maximum.accumulate(ys[idx])
    return img, xs, ys


def _color_ext(img, xs, ys, strip=512):
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        Ln = np.interp(L, xs, ys)
        C = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a))
        # sky: blue hues get deep and clean; foliage and flowers richer; whites stay white
        sky = np.clip(1 - np.abs(hue + 100) / 45, 0, 1) * np.clip((L - 35) / 15, 0, 1) * np.clip((C - 3) / 5, 0, 1)
        g = 1.05 + 0.45 * sky
        g = g * (1 - 0.5 * np.clip((8 - C) / 6, 0, 1) * (1 - sky))   # near-neutral stucco: keep clean
        # warm light surfaces (cream stucco, beige paving) are not pushed further: they turn golden
        g = np.where((hue > 40) & (hue < 110) & (L > 55), np.minimum(g, float(os.environ.get("HSH_EXT_WARMCAP", "0.70"))), g)
        Cn = np.minimum(C * g, 70)
        f = Cn / np.maximum(C, 1e-4)
        lab[..., 0] = Ln - 3 * sky * np.clip((Ln - 60) / 20, 0, 1)
        an, bn = a * f, b * f
        # a clear sky is blue leaning to cyan (HSH finals about -98 deg), never lavender: pull
        # violet-ish sky hues toward it
        th = np.deg2rad(_EXT_SKY_HUE)
        hr = np.deg2rad(hue)
        dh = np.angle(np.exp(1j * (th - hr))) * 0.8 * sky
        cs, sn = np.cos(dh), np.sin(dh)
        lab[..., 1] = an * cs - bn * sn
        lab[..., 2] = an * sn + bn * cs
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


_EXT_SKY_HUE = float(os.environ.get('HSH_EXT_SKY_HUE', '-100'))



# ------------------------------------------------------------------ sky --
# A grey, hazy or blown-out sky gets replaced with a clean blue sky. A sky that is already blue
# is kept (and enriched by the exterior colour step). Real sky photos can be dropped into a
# "skies" folder next to this file and are used instead of the generated sky.

SKY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skies')


def _fbm(h, w, rng, octaves=6, stretch=3.0):
    acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        gh = max(2, int(2 * 2 ** o) * 2); gw = max(2, int(gh * w / max(h, 1) / stretch))
        n = rng.standard_normal((gh, gw)).astype(np.float32)
        acc += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= 0.55
    acc /= tot
    return (acc - acc.mean()) / (acc.std() + 1e-6)


def _make_sky(h, w, seed):
    """Clear California-blue sky, paler toward the horizon, with thin high wispy clouds."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top = np.array([0.22, 0.47, 0.84], np.float32); hor = np.array([0.74, 0.85, 0.96], np.float32)
    t = np.clip(y, 0, 1) ** 0.75
    sky = top[None, None, :] * (1 - t[..., None]) + hor[None, None, :] * t[..., None]
    sky = np.broadcast_to(sky, (h, w, 3)).copy()
    sw_, sh_ = 768, max(64, int(768 * h / w))
    n1 = _fbm(sh_, sw_, rng, octaves=7, stretch=9.0)
    n2 = _fbm(sh_, sw_, rng, octaves=5, stretch=4.0)
    ridge = 1 - np.abs(np.tanh(n1 * 0.9))
    c = np.clip((ridge - 0.45) / 0.55, 0, 1) ** 1.4 * np.clip((n2 + 0.5) / 1.2, 0, 1)
    c = cv2.GaussianBlur(c, (0, 0), sigmaX=2.5, sigmaY=0.8)
    c *= np.clip(0.35 + 0.9 * np.linspace(0, 1, sh_)[:, None], 0, 1)
    c = cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    sky = sky * (1 - 0.8 * c) + np.array([0.97, 0.97, 0.98], np.float32) * 0.8 * c
    sky += rng.normal(0, 0.004, sky.shape).astype(np.float32)
    return np.clip(sky, 0, 1).astype(np.float32)


def _load_sky(h, w, seed):
    try:
        files = sorted(f for f in os.listdir(SKY_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    except Exception:
        files = []
    if files:
        im = cv2.imread(os.path.join(SKY_DIR, files[seed % len(files)]))
        if im is not None:
            im = im[..., ::-1].astype(np.float32) / 255
            sc = max(w / im.shape[1], h / im.shape[0])
            im = cv2.resize(im, (int(im.shape[1] * sc + 1), int(im.shape[0] * sc + 1)), interpolation=cv2.INTER_AREA)
            x0 = (im.shape[1] - w) // 2
            return im[:h, x0:x0 + w].copy()
    return _make_sky(h, w, seed)


def _sky_mask(img):
    """Find a grey/blown sky (smooth, bright, touching the top, not a wall) at low resolution."""
    h, w = img.shape[:2]
    sw = 1000; sh = int(round(sw * h / w))
    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    Y = sm.mean(2)
    tex = cv2.blur(np.abs(Y - cv2.GaussianBlur(Y, (0, 0), 1.5)), (9, 9))
    skyish = (L > 68) & (tex < 0.018) & ((np.hypot(a, b) < 14) | (b < -8)) & (a < 6)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(skyish.astype(np.uint8), connectivity=4)
    core = np.zeros((sh, sw), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, ar = st[i]
        if y <= 2 and ar > sw * sh * 0.01:
            sel = lbl == i
            # a sky never runs down to the ground and is never warm like sunlit stucco/walls
            mL, mb = float(np.median(L[sel])), float(np.median(b[sel]))
            if y + bh > 0.80 * sh or mb > 3 or float(np.median(a[sel])) > 3:
                continue
            # an overcast/blown sky is the brightest thing in the shot; a shaded wall is not
            if mb > -6 and mL < 78:
                continue
            ai_sky = getattr(_sky_mask, 'ai_sky', None)
            if ai_sky is not None:
                sk = float(cv2.resize(ai_sky, (sw, sh), interpolation=cv2.INTER_LINEAR)[sel].mean())
                if sk < 0.5:
                    _wlog(f'sky: bright smooth area at top is not sky (AI {sk:.2f}) -> kept (wall/building)')
                    continue
            core[sel] = 1
    if core.sum() < sw * sh * 0.05:
        return None, None
    rows = np.nonzero(core.any(1))[0]
    info = {'L': float(np.median(L[core > 0])), 'b': float(np.median(b[core > 0])),
            'C': float(np.median(np.hypot(a, b)[core > 0])), 'frac': float(core.mean()),
            'bottom': float(rows.max() / sh)}
    return core, info


def _sky_alpha(img, core, solid_tex=0.01):
    """Soft, natural matte: open sky = 1, leaves/branches partially see-through by how much
    sky shows in each pixel (no hard cut-out edge). Also returns the old sky colour field."""
    h, w = img.shape[:2]
    sw = 2000; sh = int(round(sw * h / w))
    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    c = cv2.resize(core.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
    c = (c > 0.5).astype(np.float32)
    Y = sm.mean(2)
    # old sky colour, spread smoothly into the trees from the open sky around them
    sig = 40
    den = cv2.GaussianBlur(c, (0, 0), sig) + 1e-4
    sold = np.stack([cv2.GaussianBlur(sm[..., i] * c, (0, 0), sig) / den for i in range(3)], 2)
    far = den < 0.02
    if far.any():
        med = np.array([np.median(sm[..., i][c > 0]) for i in range(3)], np.float32)
        sold[far] = med
    Ys = sold.mean(2)
    # local foreground level: the darkest nearby leaf/branch
    fg = cv2.erode(Y, np.ones((9, 9), np.uint8))
    fg = np.minimum(cv2.GaussianBlur(fg, (0, 0), 3), Ys - 0.12)
    alpha = np.clip((Y - fg) / np.maximum(Ys - fg, 0.05), 0, 1)
    # only around the sky and above the horizon; never on solid bright things away from it
    # sky seen through a tree can be anywhere above the horizon, not only next to open sky
    near = np.maximum(cv2.GaussianBlur(cv2.dilate(c, np.ones((241, 241), np.uint8)), (0, 0), 20),
                      np.clip((Y - (Ys - 0.04)) / 0.04, 0, 1))
    bottom = int(np.nonzero(c.any(1))[0].max()) if c.any() else 0
    ramp = np.clip((bottom + 20 - np.arange(sh, dtype=np.float32)) / 40, 0, 1)[:, None]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    colourful = np.clip((np.hypot(lab[..., 1], lab[..., 2]) - 14) / 10, 0, 1) * (lab[..., 2] > -6)
    alpha = alpha * near * ramp * (1 - colourful)
    if solid_tex > 0.01:
        # windows: the open sky reaches as far as bright, smooth pixels connect to it (stopped
        # by the outline of anything in front of it)
        gx = cv2.Sobel(Y, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(Y, cv2.CV_32F, 0, 1, ksize=3)
        M = ((Y > Ys - 0.05) & (np.hypot(gx, gy) < 0.06)).astype(np.uint8) | (c > 0.5).astype(np.uint8)
        nM, lM = cv2.connectedComponents(M, connectivity=4)
        hit = np.unique(lM[(c > 0.5) & (M > 0)])
        hit = hit[hit > 0]
        c = np.maximum(c, np.isin(lM, hit).astype(np.float32))
        _sky_alpha.grown = c
        # bright smooth patches enclosed by something else (washed-out faces of a rooftop unit,
        # a sign) are that object, not sky: they stay solid. Small gaps between leaves still
        # show the sky.
        st_ = cv2.connectedComponentsWithStats(M, connectivity=4)[2]
        big = np.zeros(nM, bool); big[1:] = st_[1:, cv2.CC_STAT_AREA] > 120
        big[hit] = False
        # ...but patches brighter than the sky around them are blown-out sky (no data), not an object
        cnt = np.bincount(lM.ravel(), minlength=nM).astype(np.float32)
        dY = np.bincount(lM.ravel(), weights=(Ys - Y).ravel(), minlength=nM) / np.maximum(cnt, 1)
        big &= dY > -0.03
        enc = cv2.dilate(big[lM].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        alpha = alpha * (1 - cv2.GaussianBlur(enc, (0, 0), 1.0))
    alpha = np.maximum(alpha, cv2.GaussianBlur(c, (0, 0), 1.5))
    # big smooth bright things that are not the sky (a white roof/fascia) stay as they are
    tex = cv2.blur(np.abs(Y - cv2.GaussianBlur(Y, (0, 0), 1.5)), (15, 15))
    solid = ((tex < 0.01) & (c < 0.5) & (Y > 0.5) & (Y < Ys - 0.08)).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    if solid_tex > 0.01:
        # windows: things standing in front of the sky (rooftop units, signs, walls) are solid
        # even with some texture of their own; leaves are much busier and green
        s2 = ((tex < solid_tex) & (c < 0.5) & (Y > 0.35) & (Y < Ys - 0.06) & (lab[..., 1] > -6)).astype(np.uint8)
        s2 = cv2.morphologyEx(s2, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        # out to its own edge (the edge pixels are busy, but still darker than the sky)
        s2 = cv2.dilate(s2, np.ones((7, 7), np.uint8)) & (Y < Ys - 0.03) & (c < 0.5)
        solid = np.maximum(solid, s2.astype(np.uint8))
    alpha *= 1 - cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2)
    # bring to full size following the fine detail of leaves and fronds
    alpha = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sold = cv2.resize(sold.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha, 0, 1), sold


OPTIONS = {'sky_replace': False, 'look': 'hsh'}   # set per job by the app ("Sky" choice when starting an edit)


def _sky_color_only(img, alpha, core):
    """Pale or grey sky: keep the real sky (its clouds, haze and gradient) and only give it
    colour. Each pixel shifts by its sky share, so tree and roof edges keep their own colour and
    no glow or cut-out line appears around them."""
    th = np.deg2rad(_EXT_SKY_HUE)
    out = np.empty_like(img)
    h, w = img.shape[:2]
    # only the sky itself and the thin edges around it (never a road, wall or leaves lower down)
    cf = cv2.resize(core.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    r = max(3, w // 600)
    near = cv2.dilate(cf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    near = cv2.GaussianBlur(near.astype(np.float32), (0, 0), r / 2)
    alpha = np.minimum(alpha, np.maximum(near, cf.astype(np.float32)))
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        a3 = np.clip(alpha[y0:y1], 0, 1).astype(np.float32)
        lab = cv2.cvtColor(np.clip(img[y0:y1], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        # white parts (clouds, near-white haze) keep less colour, like a real sky
        Ct = 32 * np.clip((97 - L) / 20, 0.25, 1)
        k = 0.85 * a3
        lab[..., 1] = A + k * (Ct * np.cos(th) - A)
        lab[..., 2] = B + k * (Ct * np.sin(th) - B)
        # a blown-white sky cannot hold colour: bring it down a little, only where it is sky
        lab[..., 0] = L - a3 * np.maximum(L - 84, 0) * 0.5
        out[y0:y1] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    _wlog(f'sky colour added (no replacement) on {100 * float((alpha > 0.5).mean()):.1f}% of the photo')
    return out


def _sky_replace(img, seed=0):
    core, info = _sky_mask(img)
    if core is None:
        return img
    if DEBUG_WIN:
        print('sky', {k: round(v, 2) for k, v in info.items()})
    replace = OPTIONS.get('sky_replace') or os.environ.get('HSH_EXT_SKY_MODE') == 'replace'
    if info['b'] < -14 and info['L'] < 90 and not replace:      # a real blue sky stays
        return img
    alpha, sold = _sky_alpha(img, core)
    if not replace:
        return _sky_color_only(img, alpha, core)
    _wlog('sky replaced (chosen when the edit was started)')
    h, w = img.shape[:2]
    hs = max(8, int(h * min(1.0, info['bottom'] + 0.08)))
    sky = _load_sky(hs, w, seed)
    full = np.empty_like(img); full[:hs] = sky; full[hs:] = sky[-1:]
    # swap only the sky's share of each pixel: leaf edges keep their own colour, thin twigs
    # and fronds stay crisp, and there is no cut-out line
    # where a pixel is (almost) all sky, any extra brightness of the old sky must go too
    a3 = alpha[..., None]
    sold = sold + a3 ** 3 * np.maximum(img - sold, 0)
    out = img + a3 * (full - sold)
    return np.clip(out, 0, 1).astype(np.float32)


def _l_curve(img, xs, ys, strip=512):
    xs = np.asarray(xs, np.float32); ys = np.asarray(ys, np.float32)
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1), cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.interp(lab[..., 0], xs, ys)
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _colour_nr(img, strip=512):
    """Colour noise reduction (like Lightroom's Color slider): small specks whose colour differs
    from the surface around them (pale flecks on sunlit stucco) take the surrounding colour.
    Brightness and texture are untouched; colours only spread a few pixels."""
    h, w = img.shape[:2]
    sig = max(1.5, w / 2000.0)
    pad = int(4 * sig) + 2
    out = np.empty_like(img)
    for y0 in range(0, h, strip):
        a, b = max(0, y0 - pad), min(h, y0 + strip + pad)
        lab = cv2.cvtColor(np.clip(img[a:b], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        # don't carry colour across real edges (roof line against sky)
        edge = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(L, (0, 0), 1.5), cv2.CV_32F)), (0, 0), 2)
        wgt = np.clip((6.0 - edge) / 4.0, 0, 1)
        for c in (1, 2):
            sm = cv2.GaussianBlur(lab[..., c], (0, 0), sig)
            lab[..., c] = lab[..., c] * (1 - wgt) + sm * wgt
        res = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        out[y0:y0 + strip] = np.clip(res[y0 - a:y0 - a + min(strip, h - y0)], 0, 1)
    return out


_GREEN = [float(x) for x in os.environ.get('HSH_EXT_GREEN', '1.45,0.9').split(',')]


def _sky_smooth(img):
    """Open sky is smooth in an editor's final; drone and high-ISO files leave colour grain in it.
    Smooth only clear-sky pixels away from edges (wires, branches and rooflines stay sharp)."""
    if os.environ.get('HSH_EXT_SKYSMOOTH', '1') != '1':
        return img
    h, w = img.shape[:2]
    sc = max(1.0, w / 3000.0)
    sm = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    sky = np.clip(1 - np.abs(hue + 100) / 40, 0, 1) * np.clip((L - 45) / 10, 0, 1) * np.clip((C - 6) / 6, 0, 1)
    edge = cv2.blur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0)), (3, 3))
    sky = sky * np.clip((2.5 - edge) / 1.5, 0, 1)
    sky = cv2.erode(sky, np.ones((3, 3), np.uint8))
    if float(sky.mean()) < 0.01:
        return img
    m = cv2.resize(cv2.GaussianBlur(sky, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    # thin dark lines in the sky (power lines, cables) found at full size and kept sharp: at a
    # quarter size they were too faint to count as edges and got blurred away
    Lf = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    k_ = max(5, int(round(5 * sc))) | 1
    bh = cv2.morphologyEx(Lf, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_)))
    wire = cv2.dilate((bh > 0.8).astype(np.float32), np.ones((3, 3), np.uint8))
    wire = cv2.GaussianBlur(wire, (0, 0), 1.0)
    m = m * (1 - np.clip(wire * 1.5, 0, 1))[..., None]
    del Lf, bh, wire
    soft = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.2 * sc)
    _wlog(f'sky grain smoothed on {100 * float(sky.mean()):.1f}% of the photo')
    return (img * (1 - m) + soft * m).astype(img.dtype)


def _foliage(img):
    """Editor-style greens on exteriors: lawns, hedges and trees richer and a little deeper
    (Raj's hedges have ~2.5x the colour of a plain RAW). Only green hues are touched, so cream or
    yellow stucco, sky, wood and neutral surfaces stay as they are."""
    gain, dark = _GREEN
    if gain <= 1.0 and dark >= 1.0:
        return img
    out = np.empty_like(img)
    h = img.shape[0]
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        lab = cv2.cvtColor(np.clip(img[y0:y1], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(A, B)
        hue = np.degrees(np.arctan2(B, A))                                  # green ~ 100-170 deg
        w = np.clip((hue - 100) / 15, 0, 1) * np.clip((180 - hue) / 15, 0, 1)
        w = w * np.clip((C - 3) / 6, 0, 1) * np.clip((92 - L) / 10, 0, 1)    # not neutrals, not glare
        k = 1 + (gain - 1) * w / (1 + np.maximum(C - 25, 0) / 25)           # already-rich greens less
        lab[..., 1] = A * k
        lab[..., 2] = B * k
        lab[..., 0] = L * (1 - (1 - dark) * w)
        out[y0:y1] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


_SIMPLE_NEUTRAL = float(os.environ.get('HSH_SIMPLE_NEUTRAL', '1.0'))
_SIMPLE_BLACK = os.environ.get('HSH_SIMPLE_BLACK', '0') == '1'   # off: Raj keeps open shadows on landscapes (Darro)
_SIMPLE_DEF = [float(x) for x in os.environ.get('HSH_SIMPLE_DEF', '0.8,0.35').split(',')]   # texture, clarity
_SIMPLE_BP = float(os.environ.get('HSH_SIMPLE_BP', '8'))
_SIMPLE_SKYBLUE = float(os.environ.get('HSH_SIMPLE_SKYBLUE', '1.0'))
_SIMPLE_TOPDOWN_CON = float(os.environ.get('HSH_SIMPLE_TOPDOWN_CON', '1.12'))
_SIMPLE_WHITE = float(os.environ.get('HSH_SIMPLE_WHITE', '0.80'))   # linear value the 99th percentile should reach


def _is_drone(items):
    it = items[0] if items else {}
    name = os.path.basename(str(it.get('path', ''))).upper()
    make = str(it.get('make', '') or '').upper()
    model = str(it.get('model', '') or '').upper()
    return name.startswith('DJI') or 'DJI' in make or model.startswith('FC') or 'HASSELBLAD L' in model


def _process_exterior_simple(lin, items):
    """One exposure (drone shots, single exterior photos): edited like Camera Raw, with global
    sliders only (exposure, highlights, shadows, contrast, vibrance). Nothing is masked or edited
    region by region, so sky, trees and edges stay natural with no glow around plants."""
    k_ = _envf('HSH_SIMPLE', [0.17, 1.8, 0.9, 1.12, 1.75])   # mid grey, highlights, shadows, contrast, vibrance
    mid, hl, sh, con, vib = k_
    Y = cv2.resize(lin, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).mean(2)
    k = float(np.clip(mid / max(float(np.median(Y)), 1e-5), 0.5, 4.0))       # exposure
    x = np.maximum(lin * k, 0)
    Yl = np.maximum(x.mean(2), 1e-7)
    # highlights: soft shoulder above mid-tones (recovers sky and sunlit grass, global)
    W = float(np.clip(np.percentile(Yl[::7, ::7], 99.8), 1.0, 16.0))
    Yh = Yl / (1 + hl * Yl / W * (Yl / W))
    # shadows: lift the dark end (log-like), global
    Ys = Yh * (1 + sh * np.exp(-Yh / 0.06))
    # white anchor: when the brightest big surfaces sit well under white (a white roof shot
    # straight down, where the roof IS the mid-tone), lift the whole photo so they read white
    # like the editor's (Raj's roofs ~L 85-99); photos whose sky/whites are already bright are
    # left as they are
    p99 = float(np.percentile(Ys[::7, ::7], 99))
    # straight-down shots get extra contrast later, which brightens their whites again
    sky0_ = (getattr(_scene_kind, 'last', None) or {}).get('sky', 1.0)
    white_ = _SIMPLE_WHITE * (0.82 if sky0_ < 0.02 else 1.0)
    lift = float(np.clip(white_ / max(p99, 1e-5), 1.0, 2.5 if sky0_ < 0.02 else 1.45))
    if lift > 1.02:
        Ys = Ys * lift
        _wlog(f'single exterior: whites lifted x{lift:.2f}')
    g = (Ys / Yl)[..., None]
    x = x * g
    del Yl, Yh, Ys, g
    # keep a channel over white from shifting hue: scale the pixel down
    mx = x.max(2, keepdims=True)
    x = np.where(mx > 1, x / np.maximum(mx, 1e-6), x)
    img = np.clip(_srgb_gamma(np.clip(x, 0, 1)), 0, 1).astype(np.float32)
    del x
    lp = _lens_params(items[0].get('model', ''), items[0].get('focal'), items[0])
    if lp:
        img = _lens(img, *lp)
    # measured on a small copy: colour cast of the white/grey surfaces (white roofs, stucco,
    # concrete) and where the blacks sit
    sm_ = cv2.cvtColor(cv2.resize(img, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    neu_ = (sm_[..., 0] > 60) & (np.hypot(sm_[..., 1], sm_[..., 2]) < 12)
    da_ = db_ = 0.0
    if neu_.mean() > 0.10 and _SIMPLE_NEUTRAL > 0:
        # editors keep white surfaces white: take the cast off (only when there is a lot of them)
        da_ = -float(np.median(sm_[..., 1][neu_])) * _SIMPLE_NEUTRAL
        db_ = -float(np.median(sm_[..., 2][neu_])) * _SIMPLE_NEUTRAL
    # straight-down drone shots (no sky in the frame): Raj gives them deep blacks (asphalt) and
    # more contrast; landscapes with sky keep their open shadows (Darro)
    sky_ = (getattr(_scene_kind, 'last', None) or {}).get('sky', 1.0)
    topdown = sky_ < 0.02
    if topdown:
        con = con * _SIMPLE_TOPDOWN_CON
    bp_ = float(np.percentile(sm_[..., 0], 1))
    # black point: straight-down shots to ~L 1; others to ~L 6 (Raj's exteriors: 1st pct ~L 5, real
    # shadows - without it the photo looked cloudy)
    bp_ = float(np.clip(bp_ - 1.0, 0, 12)) if (_SIMPLE_BLACK or topdown) else float(np.clip(bp_ - _SIMPLE_BP, 0, 8))
    if topdown:
        # asphalt / dark ground towards near-black like the editor's (10th percentile ~L 11)
        p10_ = float(np.percentile(sm_[..., 0], 10)) - bp_
        bp2_ = float(np.clip(p10_ - 12.0, 0, 20))
    else:
        bp2_ = 0.0
    if abs(da_) + abs(db_) > 0.3 or bp_ > 0.5:
        _wlog(f'single exterior: white surfaces neutral (a {da_:+.1f}, b {db_:+.1f}), black point {bp_:.1f}')
    del sm_, neu_
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], 512):
        lab = cv2.cvtColor(img[y0:y0 + 512], cv2.COLOR_RGB2LAB)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        if bp_ > 0:
            L = np.maximum(L - bp_ * np.clip(1 - L / 60, 0, 1), 0)            # blacks down, whites kept
        if bp2_ > 0:
            L = np.maximum(L - bp2_ * np.clip(L / 25, 0, 1) * np.clip((60 - L) / 35, 0, 1), 0)   # dark ground deeper
        A += da_ * np.clip((L - 20) / 30, 0, 1)
        B += db_ * np.clip((L - 20) / 30, 0, 1)
        lab[..., 0] = np.clip(50 + (L - 50) * con, 0, 100)                     # contrast
        C = np.hypot(A, B)
        f = 1 + (vib - 1) * np.clip(1 - C / 60, 0, 1)                         # vibrance: dull colours more
        lab[..., 1] = A * f
        lab[..., 2] = B * f
        if _SIMPLE_SKYBLUE != 1:
            # deeper blue sky like Raj's (b* ~-31): blues only, more where already blue
            bl = np.clip((-lab[..., 2] - 4) / 10, 0, 1) * np.clip((lab[..., 0] - 35) / 20, 0, 1)
            fb = 1 + (_SIMPLE_SKYBLUE - 1) * bl
            lab[..., 1] *= fb
            lab[..., 2] *= fb
        out[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    # definition: texture (fine detail) + clarity (local contrast), global like the ACR sliders
    img = _sharpen(out, amt=_SIMPLE_DEF[0], lc=_SIMPLE_DEF[1] * (1.4 if topdown else 1.0))
    del out
    if OPTIONS.get('sky_replace'):
        try:
            img = _sky_replace(img, seed=sum(map(ord, os.path.basename(items[0].get('path', 'x')))))
        except Exception as e:
            _wlog(f'sky replace skipped: {e}')
    img, Mw = _verticals(img, top_bias=_VERT_TOPBIAS)
    _wlog(f'single exterior: global edit only (exposure x{k:.2f})')

    def geometry(other):
        o = _lens(other, *lp) if lp else other
        if Mw is not None:
            o = cv2.warpPerspective(o, Mw, (o.shape[1], o.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return o
    return img, geometry


def _defringe(img, px=None):
    """Purple / lavender fringes on leaves and wires against a bright sky (like Camera Raw's
    Defringe 'purple'): near strong edges, magenta-blue pixels lose their magenta."""
    h, w = img.shape[:2]
    r = max(2, int(round(w / 1500)))
    out = np.empty_like(img)
    for y0 in range(0, h, 512):
        ya, yb = max(0, y0 - 16), min(h, y0 + 512 + 16)
        lab = cv2.cvtColor(np.clip(img[ya:yb], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
        e = (np.hypot(gx, gy) > 40).astype(np.uint8)
        e = cv2.GaussianBlur(cv2.dilate(e, np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(np.float32), (0, 0), r)
        purple = np.clip((A - 1.5) / 6, 0, 1) * np.clip((-B - 1) / 6, 0, 1) * np.clip((L - 35) / 20, 0, 1)
        k = np.clip(e * 1.5, 0, 1) * purple
        lab[..., 1] = A * (1 - k)
        lab[..., 2] = B * (1 - 0.5 * k)          # and a little less blue: the leaf edge, not sky
        res = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        out[y0:min(h, y0 + 512)] = res[y0 - ya:y0 - ya + min(512, h - y0)]
    return out


def _process_exterior(frames, items):
    if len(frames) == 1 and os.environ.get('HSH_SINGLE_EXT_SIMPLE', '1') == '1':
        sl = getattr(_merge_ext, 'single_lin', None)
        lin = sl if (sl is not None and sl.shape[:2] == frames[0].shape[:2]) else _srgb_lin(frames[0])
        _merge_ext.single_lin = None
        return _process_exterior_simple(lin, items)
    lin = _merge_ext(frames)
    img, xs, ys = _tone_ext(lin)
    del lin
    if _EXT_SHADOWS > 0:
        try:
            img = _ext_shadows(img, _EXT_SHADOWS)
        except Exception as e:
            _wlog(f'exterior shadows skipped: {e}')
    if _EXT_DEFRINGE:
        img = _defringe(img)
    lp = _lens_params(items[0].get('model', ''), items[0].get('focal'), items[0])
    if lp:
        img = _lens(img, *lp)
    # white balance: half-way towards neutral stucco/trim (keeps warm sun, removes casts)
    s, m = _whites(img, lum_q=45)
    ref = s[m].mean(0)
    gwb = ref.mean() / np.maximum(ref, 1e-4)
    gwb = 1 + float(os.environ.get('HSH_EXT_WB', '0.75')) * (gwb - 1)   # mostly neutral; cream stucco keeps a little warmth
    gwb = gwb * np.array([1.0, 1.0, 0.975])
    img = np.clip(img * (gwb / gwb.mean()).astype(np.float32)[None, None, :], 0, 1)
    img = _color_ext(img, xs, ys)
    img = _foliage(img)
    img = _sky_smooth(img)
    img = _colour_nr(img)
    # HSH exterior finish (Vanessa's Photoshop pass on update 9: brightness +2, contrast +3)
    if _EXT_FINISH:
        img = _l_curve(
            img, [0, 6.7, 21.6, 31.4, 55.3, 62.7, 71.8, 79.2, 100], [0, 9.2, 25.9, 36.1, 61.0, 67.6, 76.8, 83.6, 100])
    img = _sharpen(img, amt=0.45, lc=0.03)
    try:
        img = _remove_dust(img)
    except Exception:
        pass
    try:
        img = _pop(img, clarity=_EXT_POP[0], vib=_EXT_POP[1], warm=_EXT_POP[2])
    except Exception:
        pass
    try:
        _sky_mask.ai_sky = None
        net = _seg_load()
        if net is not None:
            global _seg_net
            hh, ww = img.shape[:2]
            W = 768; H = max(32, int(round(hh * W / ww / 32)) * 32)
            x = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
            net.setInput(np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32))
            lg = net.forward()[0].astype(np.float32)
            _seg_net = None; del net; gc.collect()
            lg -= lg.max(0, keepdims=True); pr = np.exp(lg); pr /= pr.sum(0, keepdims=True)
            _sky_mask.ai_sky = pr[2].astype(np.float32)
            del lg, pr
        img = _sky_replace(img, seed=sum(map(ord, os.path.basename(items[0].get('path', 'x')))))
    except Exception as e:
        _wlog(f'sky replace skipped: {e}')
    img = _contrast_vibrance(img, _FIN_EXT)
    img, Mw = _verticals(img, top_bias=_VERT_TOPBIAS)

    def geometry(other):
        o = _lens(other, *lp) if lp else other
        if Mw is not None:
            o = cv2.warpPerspective(o, Mw, (o.shape[1], o.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return o
    return img, geometry



# ------------------------------------------------------------ interiors v2 --
# How HSH editors do it: the room comes from the brightest bracket (true colour, soft light),
# blown spots are filled from the darker brackets pixel by pixel (no blurred masks, no halos),
# then window views are pulled from the bracket that shows them, with an edge-aware mask.

_INT_Q = np.array([1, 10, 50, 90, 99], np.float32)
def _envf(name, default):
    v = os.environ.get(name)
    return [float(x) for x in v.split(',')] if v else default


_INT_TARGET = np.array(_envf('HSH_INT_TARGET', [6, 30, 72, 85, 93]), np.float32)   # HSH interior finals (L*)
_INT_CHROMA = _envf('HSH_INT_CHROMA', [0.70])[0]
_INT_POP = _envf('HSH_INT_POP', [0.30, 0.12, 0.10])          # clarity, vibrance, warmth


def _tone_int(lin):
    s = cv2.resize(lin, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA).mean(2)
    k = 0.30 / max(float(np.median(s)), 1e-6)
    W = float(np.clip(np.percentile(s * k, 97) * 1.3, 1.0, 6.0))

    def rein(Y):
        return Y * (1 + Y / (W * W)) / (1 + Y) * (1 + 1 / W)
    # gentle top end: light fixtures and the glow around them keep their shape instead of
    # flattening to pure white (global curve, so no halos)
    knee = 0.72
    ymax = float(rein(max(float(np.percentile(s * k, 99.97)), W)))
    sc = max((ymax - knee) / 3.0, 0.02)
    out = np.empty_like(lin)
    for y0 in range(0, lin.shape[0], 512):
        x = lin[y0:y0 + 512] * k
        Y = np.maximum(x.mean(2), 1e-7)
        Yt = rein(Y)
        Yt = np.where(Yt > knee, knee + (0.985 - knee) * (1 - np.exp(-(Yt - knee) / sc)), Yt)
        xt = x * (Yt / Y)[..., None]
        out[y0:y0 + 512] = np.clip(_srgb_gamma(np.clip(xt, 0, 1)), 0, 1)
    return out


def _curve_to(img, q, target, mix, strip=512, chroma=1.0, stats_from=None):
    src_ = img if stats_from is None else stats_from
    lab = cv2.cvtColor(cv2.resize(src_, None, fx=0.15 * img.shape[1] / src_.shape[1], fy=0.15 * img.shape[1] / src_.shape[1],
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    qq = np.percentile(lab[..., 0], q)
    tgt = (1 - mix) * qq + mix * target
    xs = np.concatenate([[0], qq, [100]]); ys = np.concatenate([[0], tgt, [max(tgt[-1] + 2, 96)]])
    xs, idx = np.unique(xs, return_index=True); ys = np.maximum.accumulate(ys[idx])
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1), cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.interp(lab[..., 0], xs, ys)
        lab[..., 1] *= chroma
        lab[..., 2] *= chroma
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


# ---- AI scene labels (SegFormer-B2, ADE20K, ONNX, run with OpenCV) ---------------------------
# Recognises windows / sky / trees vs. things standing in front of them (plants, lamps, furniture).
# Used only to guide window recovery; if the model can't load, the rule-based path runs as before.
SEG_URL = 'https://huggingface.co/Xenova/segformer-b2-finetuned-ade-512-512/resolve/main/onnx/model.onnx'
AI_WINDOWS = os.environ.get('HSH_AI_WINDOWS', '1') != '0'
_SEG_OUT = (8, 14, 2, 4, 72, 63, 58, 1, 25, 9, 6, 20, 32, 16, 68, 13, 11, 29, 48, 84, 87, 93)   # window, door (glass sliders: only used where the bright frame is blown), sky, tree, palm, blind ...
_SEG_IN = (17, 66, 36, 85, 82, 134, 135, 125, 19, 30, 23, 15, 39, 18, 12, 64, 97, 0, 3, 5)   # plant, flower, lamp, chandelier ... + wall, floor, ceiling (sunlit room surfaces next to glass)
_seg_net = None


def _seg_load():
    global _seg_net
    if _seg_net is not None or not AI_WINDOWS:
        return _seg_net
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get('HSH_SEG_MODEL', ''), os.path.join(here, 'models', 'segformer-b2-ade.onnx'),
             os.path.join(os.path.expanduser('~'), '.cache', 'hsh', 'segformer-b2-ade.onnx'),
             '/tmp/hsh/segformer-b2-ade.onnx']
    path = next((c for c in cands if c and os.path.exists(c) and os.path.getsize(c) > 50e6), None)
    try:
        if path is None:
            import urllib.request
            for d in (os.path.dirname(cands[2]), os.path.dirname(cands[3])):
                try:
                    os.makedirs(d, exist_ok=True)
                    tmp = os.path.join(d, 'segformer-b2-ade.onnx.part')
                    print('[ai] ' + 'downloading AI window model (110 MB, first run only)', flush=True)
                    urllib.request.urlretrieve(SEG_URL, tmp)
                    path = tmp[:-5]; os.replace(tmp, path)
                    break
                except Exception as e:
                    print('[ai] ' + f'model download to {d} failed: {e}', flush=True)
        if path:
            _seg_net = cv2.dnn.readNetFromONNX(path)
            _seg_load.n = getattr(_seg_load, 'n', 0) + 1
            if _seg_load.n == 1:
                print('[ai] ' + f'AI window model loaded from {path}', flush=True)
    except Exception as e:
        print('[ai] ' + f'AI window model unavailable ({e}); using rules only', flush=True)
        _seg_net = None
    return _seg_net


def _scene_labels(img, sw, sh, W=1024):
    """Probability that each pixel is outside view (window/sky/tree...) or an indoor object in
    front of a window (plant, lamp, furniture), at sw x sh, edges snapped to the photo."""
    global _seg_net
    net = _seg_load()
    if net is None:
        return None
    try:
        h, w = img.shape[:2]
        H = max(32, int(round(h * W / w / 32)) * 32)
        x = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        net.setInput(np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32))
        lg = net.forward()[0].astype(np.float32)
        # OpenCV keeps the network's working buffers (~2 GB) alive after forward(): drop the
        # network now and reload it next photo (~0.5 s) so the merge below has the memory
        _seg_net = None; del net; gc.collect()
        lg -= lg.max(0, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(0, keepdims=True)
        out = pr[list(_SEG_OUT)].sum(0); ind = pr[list(_SEG_IN)].sum(0)
        # sky or any outside view (the glass itself is often labelled 'window'), for the sky fill
        _scene_labels.sky = cv2.resize(np.maximum(pr[2], out), (sw, sh), interpolation=cv2.INTER_LINEAR)
        _scene_labels.sky_only = cv2.resize(pr[2], (sw, sh), interpolation=cv2.INTER_LINEAR)
        del lg, pr
        g = cv2.resize(cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        res = []
        for q in (out, ind):
            q = cv2.resize(q, (sw, sh), interpolation=cv2.INTER_LINEAR)
            res.append(np.clip(_gf(g, q.astype(np.float32), 3, 1e-3), 0, 1))
        _wlog(f'AI labels: outside view {100 * float((res[0] > 0.5).mean()):.1f}% of frame, '
              f'indoor objects {100 * float((res[1] > 0.5).mean()):.1f}%')
        return res
    except Exception as e:
        print('[ai] ' + f'AI labels failed ({e}); using rules only', flush=True)
        return None


def _window_pull(img, frames, rad, lin=None):
    """Blown windows -> view from the bracket that shows it, edge-aware mask (no halos)."""
    _window_pull.mask = None
    _window_pull.open = None
    _window_pull.sky = None
    base = frames[0]
    h, w = base.shape[:2]
    sw = 1500; sh = int(round(sw * h / w))
    b_s = cv2.resize(base.max(2), (sw, sh), interpolation=cv2.INTER_AREA)
    R = cv2.resize(rad, (sw, sh), interpolation=cv2.INTER_AREA)
    Rm = float(np.median(R))
    # windows: blown in the base AND several times brighter than the room (lit ceilings near
    # bulbs are blown too, but only ~2-3x the room)
    # windows are blown in the bright frame and either far brighter than the room (sky) or full
    # of detail in a darker frame (trees, a shaded view); blown walls/ceilings are smooth there
    ai = _scene_labels(img, sw, sh)
    mid_s = cv2.resize(frames[min(1, len(frames) - 1)].max(2), (sw, sh), interpolation=cv2.INTER_AREA)
    det = cv2.blur(np.abs(mid_s - cv2.GaussianBlur(mid_s, (0, 0), 1.5)), (15, 15)) / np.maximum(cv2.blur(mid_s, (15, 15)), 0.05)
    seed = ((b_s > 0.90) & ((R > 6 * Rm) | ((R > 1.6 * Rm) & (det > 0.035)))).astype(np.uint8)
    # shutters / mullions cut a window into many small bright pieces: join them first
    kj = max(3, sw // 150) | 1
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kj, kj)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(seed)
    keep = np.zeros_like(seed)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > sw * sh * 0.0015:
            keep[lab_ == i] = 1
    if keep.sum() == 0:
        return img
    # choose the bracket used to *analyse* the view: the brightest one with (almost) no clipped
    # pixels in the window. A half-clipped view looks flat and gets rejected as "not a window".
    # (The pixels themselves come from the linear HDR merge, which already takes the darker
    # bracket wherever a brighter one clips.)
    best, best_i = None, -1
    for i_f, f in enumerate(frames):
        vv_ = cv2.resize(f.max(2), (sw, sh), interpolation=cv2.INTER_AREA)[keep > 0]
        clip_ = float((vv_ > 0.98).mean())
        _wlog(f'bracket {i_f}: window median {float(np.median(vv_)):.2f}, clipped {100 * clip_:.1f}%')
        if i_f > 0 and clip_ < 0.02 and best is None:
            best, best_i = f, i_f
    if best is None:
        best, best_i = frames[-1], len(frames) - 1
    _wlog(f'detection bracket = {best_i} of {len(frames)}; seed {100 * seed.mean():.2f}% keep {100 * keep.mean():.2f}% of frame')
    view_s = cv2.resize(best, (sw, sh), interpolation=cv2.INTER_AREA)
    vm = view_s.max(2)
    # whole window opening: blown areas joined up (trees, mullions inside are included),
    # holes filled; the edge follows the real frame via an edge-aware filter
    ks = max(3, sw // 60) | 1
    op = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks)))
    ff = np.pad(op, 1); mask_ff = np.zeros((sh + 4, sw + 4), np.uint8)
    cv2.floodFill(ff, mask_ff, (0, 0), 1)
    op = op | (1 - ff[1:-1, 1:-1])
    # only where the view frame is brighter than the room around (glass, not wall)
    # light coming in from outside is brighter than the room in scene radiance; in a bright room
    # shaded trees are only ~1.5-2x the room, so compare in radiance (the old test compared one
    # bracket against the room and dropped most of a sunny kitchen's window)
    Rb = cv2.GaussianBlur(R, (0, 0), 3)
    op_before = int(op.sum())
    op = op * ((Rb > 1.3 * Rm) | (R > 4 * Rm)).astype(np.uint8)
    _wlog(f'opening gate kept {int(op.sum())}/{op_before} px')
    # thin bright strips (under-cabinet lights, lit edges) are not windows: trim them off so
    # they don't merge with a real window next to them
    kt = max(5, sw // 110) | 1
    op = cv2.morphologyEx(op.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kt, kt)))
    # each opening on its own: must be window-shaped and show a real view (texture), and gets
    # its own brightness so small or shaded windows are not dark holes; glare on walls,
    # lamps and reflections (smooth) are left as they were
    hp = np.abs(vm - cv2.GaussianBlur(vm, (0, 0), 2))
    n2, l2, st2, _ = cv2.connectedComponentsWithStats(op.astype(np.uint8))
    gmap = np.zeros((sh, sw), np.float32)
    shut = np.zeros((sh, sw), np.float32)
    op2 = np.zeros((sh, sw), np.float32)
    gyv = np.abs(cv2.Sobel(vm, cv2.CV_32F, 0, 1, ksize=3))
    gxv = np.abs(cv2.Sobel(vm, cv2.CV_32F, 1, 0, ksize=3))
    for i in range(1, n2):
        x, y, bw, bh, ar = st2[i]
        if ar < sw * sh * 0.0015 or ar / float(bw * bh) < 0.45:
            if ar >= sw * sh * 0.0015:
                _wlog(f'opening at ({x},{y}) {bw}x{bh} -> REJECT not window-shaped (fill {ar / float(bw * bh):.2f})')
            continue
        sel = l2 == i
        med = float(np.median(vm[sel]))
        tex = float(hp[sel].mean()) / max(med, 1e-3)
        # glass tables / floor reflections sit low in the frame; windows don't
        why = 'low texture' if tex < 0.08 else 'too dark' if med < 0.03 else 'on floor' if y > 0.66 * sh else ''
        _wlog(f'opening at ({x},{y}) {bw}x{bh} fill {ar / float(bw * bh):.2f} tex {tex:.3f} med {med:.2f} -> '
              + ('REJECT ' + why if why else 'accept'))
        if why:
            continue
        op2[sel] = 1
        if lin is not None:
            # expose so the middle of the view sits like HSH finals (trees ~ mid grey) but the
            # bright part (sky) never blows out
            # measured on outside light only (room-lit trim/slats in the opening would brighten it)
            ol_ = R[sel][R[sel] > 2.2 * Rm]
            ol_ = ol_ if ol_.size > 200 else R[sel]
            p50 = float(np.percentile(ol_, 50)); p97 = float(np.percentile(ol_, 97))
            gmap[sel] = min(0.24 / max(p50, 1e-6), 1.6 / max(p97, 1e-6))
        else:
            gmap[sel] = float(np.clip(0.62 / max(med, 1e-3), 0.7, 6.0))
        # shutters / blinds: strongly horizontal structure (slats); trees and views are not
        hv = float(gyv[sel].mean()) / max(float(gxv[sel].mean()), 1e-6)
        _wlog(f'   gain {float(gmap[sel].max()):.3f}, h/v edge ratio {hv:.2f}' + (' (shutters)' if hv > 1.25 else ''))
        if hv > 1.25:
            shut[sel] = 1
    if op2.sum() == 0:
        return img
    # an opening that is largely smooth and darker than the room photo (blinds, glare on a floor
    # under a door, a far hallway) is not a clean view: leave that whole opening as it was
    # brightness the view will actually have once rendered (radiance x this window's exposure)
    Yv = cv2.GaussianBlur(np.clip(_srgb_gamma(np.clip(R * Rm * gmap * 1.5, 0, 1)), 0, 1).astype(np.float32), (0, 0), 2)
    ltex = cv2.GaussianBlur(hp, (0, 0), 4) / np.maximum(cv2.GaussianBlur(vm, (0, 0), 4), 1e-3)
    Yr = cv2.GaussianBlur(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).mean(2), (0, 0), 2)
    # judge colour (is it foliage / sky?) at the brightness the view will be rendered at; in the
    # raw dark bracket shaded trees are almost colourless and were mistaken for blinds
    Yv0 = np.clip(_srgb_gamma(np.clip(R * Rm * gmap * 1.5, 0, 1)), 0, 1).astype(np.float32)
    vcol = view_s * (Yv0 / np.maximum(view_s.mean(2), 1e-3))[..., None]
    vlab = cv2.cvtColor(np.clip(vcol, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    va, vb_ = vlab[..., 1], vlab[..., 2]
    foliage = (va < -6) & (np.hypot(va, vb_) > 15)
    skyv = (vb_ < -10) & (vlab[..., 0] > 58) & (va < 3)
    # only light from OUTSIDE can make an opening a bad view: room-lit things inside the opening
    # (shutter slats, sills, a faucet) are kept from the room photo per pixel further down
    outside_lit = cv2.GaussianBlur(R, (0, 0), 1.5) > 2.2 * Rm
    flat_dark = (Yv < 0.85 * Yr - 0.05) & (ltex < 0.07) & ~foliage & ~skyv & outside_lit
    n3, l3 = cv2.connectedComponents((op2 > 0).astype(np.uint8))
    for i in range(1, n3):
        sel = l3 == i
        fr = float(flat_dark[sel].mean())
        ys__, xs__ = np.nonzero(sel)
        _wlog(f'   opening at ({xs__.min()},{ys__.min()}): flat-dark share {fr:.2f}'
              + (f' -> REJECT (blinds/glare/hallway) [view {float(np.median(Yv[sel])):.2f} vs room {float(np.median(Yr[sel])):.2f}, '
                 f'smooth {float((ltex[sel] < 0.07).mean()):.2f}, foliage {float(foliage[sel].mean()):.2f}, sky {float(skyv[sel].mean()):.2f}]' if fr > 0.12 else ''))
        if fr > 0.12:
            op2[sel] = 0
    if ai is not None:
        # an opening the AI doesn't see as window/outside at all (mirror, glossy cabinet, lit wall)
        n4, l4 = cv2.connectedComponents((op2 > 0).astype(np.uint8))
        for i in range(1, n4):
            sel = l4 == i
            share = float((ai[0][sel] > 0.35).mean())
            if share < 0.25:
                _wlog(f'   opening {i}: AI outside-view share {share:.2f} -> REJECT')
                op2[sel] = 0
    if op2.sum() == 0:
        return img
    # ---- matte -------------------------------------------------------------------------
    # coarse opening: the whole glass area incl. dark branches and mullions, edge snapped to the
    # radiance edge of the frame (guided filter on log radiance -> no halo onto the trim)
    guide = np.log(np.maximum(R, 1e-5)).astype(np.float32)
    guide = (guide - guide.min()) / max(float(guide.max() - guide.min()), 1e-6)
    opn = cv2.erode(op2, np.ones((3, 3), np.uint8))
    opn = np.clip(_gf(guide, opn, 2, 1e-3), 0, 1)
    opn = np.clip((opn - 0.2) / 0.6, 0, 1)
    gk = cv2.dilate(gmap, np.ones((9, 9), np.uint8))
    gmap = np.where(gmap > 0, gmap, gk)
    gmap = cv2.resize(gmap, (w, h), interpolation=cv2.INTER_NEAREST)
    opn = cv2.resize(opn, (w, h), interpolation=cv2.INTER_LINEAR)
    shut = cv2.resize(cv2.dilate(shut, np.ones((9, 9), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST)
    indoor = None
    if ai is not None:
        ind_ = np.clip((ai[1] - 0.35) / 0.3, 0, 1) * np.clip((0.75 - ai[0]) / 0.3, 0, 1)
        indoor = cv2.resize(ind_.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        _wlog(f'AI: indoor objects inside openings {100 * float(((indoor > 0.5) & (opn > 0.5)).mean()):.2f}% of frame kept as room')
    m = np.zeros((h, w), np.float32)
    Rm_full = Rm                      # R is a resize of rad, rad = lin.mean(2): same scale
    if lin is not None:
        view = np.empty_like(img)

        def rend(x):
            Yl = np.maximum(x.mean(2, keepdims=True), 1e-7)
            Yt = Yl * (1 + Yl / 4.0) / (1 + Yl) * 1.5          # soft shoulder: bright sky keeps colour
            return np.clip(_srgb_gamma(np.clip(x * (Yt / Yl), 0, 1)), 0, 1)
        dsig = max(1.5, w / 1500.0)
        # brightest light within about one slat pitch above/below each pixel: the gaps between
        # shutter slats are the brightest thing there, backlit slats are a fraction of it
        kv = max(9, int(h / 70)) | 1
        Ymax = cv2.dilate(lin.mean(2).astype(np.float32), np.ones((kv, 1), np.uint8))
        for y0 in range(0, h, 512):
            L_ = lin[y0:y0 + 512]
            g_ = gmap[y0:y0 + 512, :, None]
            # local detail in linear light: log-luminance high-pass, applied as a gain, so leaves,
            # roofs and street keep definition without changing colour
            Yl = np.maximum(L_.mean(2), 1e-7)
            lY = np.log(Yl)
            hp_ = np.clip(lY - cv2.GaussianBlur(lY, (0, 0), dsig * 4), -0.6, 0.6)
            Ld = L_ * np.exp(0.35 * hp_)[..., None]
            lo = rend(Ld * g_)
            Y = lo.mean(2, keepdims=True)
            lo = np.clip(Y + (lo - Y) * 1.35, 0, 1)
            lo = np.clip(0.5 + (lo - 0.5) * 1.12 - 0.02, 0, 1)        # crisp, less hazy view
            vlab = cv2.cvtColor(lo.astype(np.float32), cv2.COLOR_RGB2LAB)
            vlab[..., 0] = np.clip(np.interp(vlab[..., 0], [0, 20, 40, 60, 80, 100], [0, 14, 36, 60, 82, 96]), 0, 100)
            vlab[..., 1:] *= 1.12
            view[y0:y0 + 512] = np.clip(cv2.cvtColor(vlab, cv2.COLOR_LAB2RGB), 0, 1)
            # per pixel, at full resolution: things lit by the ROOM (white frames, sills, shutter
            # slats, mullions) keep the room photo, so they stay white and each slat stays crisp;
            # only light coming from OUTSIDE (sky, trees, street) is replaced by the view
            rrf = Yl / max(Rm_full, 1e-6)
            rl = cv2.cvtColor(np.clip(img[y0:y0 + 512], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
            # room-lit: radiance at room level (white trim and slats included, any colour)
            lit_by_room = np.clip((2.2 - rrf) / 0.8, 0, 1)
            # bright white room surfaces right at the glass edge count as room-lit a bit higher up
            white_room = np.clip((rl[..., 0] - 70) / 8, 0, 1) * np.clip((12 - np.hypot(rl[..., 1], rl[..., 2])) / 5, 0, 1)
            lit_by_room = np.maximum(lit_by_room, white_room * np.clip((3.0 - rrf) / 0.8, 0, 1))
            foliage = np.clip((-vlab[..., 1] - 6) / 6, 0, 1)
            # backlit shutter slats: bright in radiance (light passes them) so not "room-lit",
            # but grey and much darker in the view than in the room photo -> keep the white slat
            Lh = vlab[..., 0]
            # shutter openings: only clear sky (blue-dominant bright light, judged in linear light)
            # and outdoor foliage come from the view; slats, stiles and panels stay the white room
            # photo. Conservative on purpose: backlit shutter panels have no reliable signal
            # separating them from the view, and guessing wrong paints them teal.
            rl_, gl_, bl_ = L_[..., 0], L_[..., 1], L_[..., 2]
            sky_lin = (np.clip((bl_ / np.maximum(rl_, 1e-7) - 1.12) / 0.15, 0, 1) * (bl_ >= gl_)
                       * np.clip((rrf - 3.0) / 2.0, 0, 1))
            # ...and it must be (near) the brightest light around it: a slat lit by the sky is
            # bluish and bright too, but well below the open gap next to it
            sky_lin = sky_lin * np.clip((Yl / np.maximum(Ymax[y0:y0 + 512], 1e-7) - 0.55) / 0.2, 0, 1)
            below_sky = 1 - np.maximum(sky_lin, np.clip((-vlab[..., 1] - 8) / 6, 0, 1) * np.clip((rrf - 1.5) / 1.0, 0, 1))
            # shutter openings: every slat; other openings (arched / transom / mullion grids):
            # only clearly white-in-room, grey-and-dark-in-view structure, so trees, trunks and
            # the street are never swapped back to the hazy room photo
            Cv = np.hypot(vlab[..., 1], vlab[..., 2])
            grid = (np.clip((rl[..., 0] - 78) / 6, 0, 1) * np.clip((rl[..., 0] - Lh - 30) / 10, 0, 1)
                    * np.clip((3.5 - rrf) / 1.0, 0, 1))      # opaque, room-level radiance (trees are ~5-15x)
            backlit = np.maximum(shut[y0:y0 + 512] * below_sky, grid)
            # green only counts as the outside view when it is lit from outside; a house plant
            # standing in front of the window is room-lit and keeps the room photo
            foliage = foliage * np.clip((rrf - 1.0) / 0.6, 0, 1)
            # structure the view renders near-black but the room photo shows clearly, at about room
            # radiance: rails, mullions, frames seen against the light -> keep the room photo
            dark_struct = np.clip((18 - Lh) / 8, 0, 1) * np.clip((rl[..., 0] - 50) / 10, 0, 1) * np.clip((3.0 - rrf) / 0.8, 0, 1)
            keep_room = np.maximum(np.maximum(lit_by_room, backlit), dark_struct) * (1 - foliage)
            if indoor is not None:
                keep_room = np.maximum(keep_room, indoor[y0:y0 + 512])   # plants/lamps in front of glass
            keep_room = cv2.GaussianBlur(keep_room.astype(np.float32), (0, 0), 0.7)   # anti-alias only
            m[y0:y0 + 512] = opn[y0:y0 + 512] * (1 - keep_room)
    else:
        view = np.clip(best * gmap[..., None], 0, 1)
        Y = view.mean(2, keepdims=True)
        view = np.clip(Y + (view - Y) * 1.25, 0, 1)
        m = opn
    _wlog(f'final window mask {100 * float((m > 0.5).mean()):.2f}% of frame '
          f'(openings {100 * float((opn > 0.5).mean()):.2f}%, room-lit trim/slats kept {100 * float(((opn > 0.5) & (m < 0.5)).mean()):.2f}%)')
    _window_pull.mask = m.astype(np.float32)
    _window_pull.open = opn.astype(np.float32)
    # sky candidates, decided in linear light from the HDR merge (not after tone mapping):
    # bright, blue-dominant light inside the openings
    if lin is not None:
        sky = np.zeros((h, w), np.float32)
        for y0 in range(0, h, 512):
            L_ = lin[y0:y0 + 512]
            r_, g_, b_ = L_[..., 0], L_[..., 1], L_[..., 2]
            Yl = np.maximum(L_.mean(2), 1e-7)
            blue = np.clip((b_ / np.maximum(r_, 1e-7) - 1.15) / 0.25, 0, 1) * (b_ >= g_)
            bright = np.clip((Yl / max(Rm_full, 1e-6) - 3.0) / 3.0, 0, 1)
            sky[y0:y0 + 512] = blue * bright * m[y0:y0 + 512]
        _window_pull.sky = sky
        _wlog(f'sky candidates {100 * float((sky > 0.5).mean()):.2f}% of frame')
    out = img * (1 - m[..., None]) + view * m[..., None]
    return out



def _neutral_highlights(img, strip=512):
    """Lights, glow around fixtures and blown spots end up clean white (no cyan/blue/pink)."""
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        a, b = lab[..., 1], lab[..., 2]
        # cool (blue/lilac/cyan) tints on bright walls near fixtures go first; warm stays a bit
        cool = np.clip(-b / 6, 0, 1)
        k = 1 - 0.85 * np.clip((L - 84) / 10, 0, 1) - 0.6 * cool * np.clip((L - 70) / 10, 0, 1)
        k = np.clip(k, 0.12, 1)
        lab[..., 1] *= k
        lab[..., 2] *= k
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _remove_dust(img):
    """Sensor dust: soft round dark dots on smooth surfaces (walls, doors, ceilings, floors, sky).
    Real details (screws, handles, outlets) sit on textured or edged areas and are left alone."""
    h, w = img.shape[:2]
    sw = 2000; sh = int(round(sw * h / w)); f = w / sw
    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    labd = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L = labd[..., 0]
    # background without dark dots: grey closing removes dark features smaller than the kernel
    bg = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    res = L - bg
    # the surface around a spot must be smooth
    tex = cv2.blur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.2)), (41, 41))
    cand = ((res < -2.0) & (tex < 0.8) & (bg > 52)).astype(np.uint8)   # dust shows on light surfaces
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    Lb = cv2.GaussianBlur(L, (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(Lb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=3)) / 8
    n, lbl, st, cen = cv2.connectedComponentsWithStats(cand)
    mask = np.zeros((sh, sw), np.uint8)
    found = 0
    for i in range(1, n):
        x, y, bw, bh, ar = st[i]
        if not (50 <= ar <= 3000) or max(bw, bh) > 64 or min(bw, bh) < 8:
            continue
        if ar / float(bw * bh) < 0.55 or max(bw, bh) / max(min(bw, bh), 1) > 1.7:
            continue          # dust is a round soft dot; lines, edges, grout are not
        sel = lbl == i
        depth = float(res[sel].min())
        if depth > -5.0 or depth < -40:
            continue
        # dust is soft: no sharp edges, no bright highlight in or around it (recessed lights,
        # hooks, outlets, wood grain and painted detail all have one or the other)
        p = max(bw, bh) // 2 + 6
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(sw, x + bw + p), min(sh, y + bh + p)
        if float(grad[y0:y1, x0:x1].max()) > max(2.2, 0.16 * -depth):
            continue
        if float(res[y0:y1, x0:x1].max()) > 2.5:
            continue
        ring = cv2.dilate(sel[y0:y1, x0:x1].astype(np.uint8), np.ones((15, 15), np.uint8)) & ~sel[y0:y1, x0:x1]
        if ring.any() and float(np.std(L[y0:y1, x0:x1][ring > 0])) > 1.6:
            continue
        # dust only darkens; it doesn't change the colour (painted detail does)
        if ring.any():
            ab = labd[y0:y1, x0:x1, 1:]
            dc = np.abs(ab[sel[y0:y1, x0:x1]].mean(0) - ab[ring > 0].mean(0)).max()
            if dc > 3.0:
                continue
        mask[sel] = 255; found += 1
    if DEBUG_WIN:
        print('dust spots', found)
    if not found:
        return img
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    # inpaint only small tiles around each spot (fast at full size)
    nf, lf, sf, _ = cv2.connectedComponentsWithStats(full)
    out = img.copy()
    pad = int(12 * f) + 6
    for i in range(1, nf):
        x, y, bw, bh, _ = sf[i]
        x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        tile = cv2.inpaint(u8[y0:y1, x0:x1], full[y0:y1, x0:x1], 5, cv2.INPAINT_TELEA)
        mm = cv2.GaussianBlur((full[y0:y1, x0:x1] > 0).astype(np.float32), (0, 0), 1.5)[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - mm) + tile.astype(np.float32) / 255 * mm
    return out



def _light_mask(rad, shape):
    """Light fixtures / bulbs: compact areas far brighter than everything else in the room.
    Each diffuser is outlined with a clean convex shape (straight edges, no ragged corners)."""
    sh, sw = rad.shape
    H, W = shape[0], shape[1]
    fx, fy = W / sw, H / sh
    Rm = max(float(np.median(rad)), 1e-6)
    hi = (rad > 14 * Rm).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(hi)
    m = np.zeros((H, W), np.uint8)
    found = False
    for i in range(1, n):
        x, y, bw, bh, ar = st[i]
        if ar < 30 or ar > sw * sh * 0.01:
            continue
        sel = lbl == i
        pk = float(np.percentile(rad[sel], 90))
        core = (sel & (rad > 0.38 * pk)).astype(np.uint8)
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if cv2.contourArea(c) < 20:
                continue
            hull = cv2.convexHull(c).astype(np.float32)
            hull[:, 0, 0] = (hull[:, 0, 0] + 0.5) * fx
            hull[:, 0, 1] = (hull[:, 0, 1] + 0.5) * fy
            cv2.fillPoly(m, [np.round(hull * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
            found = True
    if not found:
        return None
    m = m.astype(np.float32) / 255
    # the dark separator bars / brackets inside a fixture stay (they are not lit)
    lit = cv2.resize((rad > 0.35 * float(np.percentile(rad[hi > 0], 90))).astype(np.float32), (W, H),
                     interpolation=cv2.INTER_LINEAR)
    m = m * np.clip(lit * 1.5, 0, 1)
    return cv2.GaussianBlur(m, (0, 0), 0.8)


def _clean_lights(img, m):
    """Lit fixture = clean, bright, smooth white panel (slightly warm), keeping its outline,
    the gaps between panels and a soft fall-off, instead of a grey blotchy diffuser."""
    if m is None:
        return img
    Y = img.mean(2)
    sm = cv2.GaussianBlur(Y, (0, 0), max(2.0, img.shape[1] / 600))
    shade = np.clip(0.955 + 0.045 * (sm - 0.6) / 0.4, 0.93, 1.0)
    white = np.stack([shade * 1.0, shade * 0.995, shade * 0.982], 2).astype(np.float32)
    return img * (1 - m[..., None]) + white * m[..., None]



def _window_sky(img, sky):
    """Sky seen through windows: a natural clear blue (like HSH finals, about L 70-76,
    chroma ~35-40, true blue not cyan), never grey or neon. Only on pixels flagged as sky in
    linear light by _window_pull (bright, blue-dominant light inside a window opening); the
    lightness variation of the real sky is kept, only its colour is brought to the target."""
    if sky is None or sky.max() < 0.3:
        _wlog('window sky: none detected')
        return img
    ys_, xs_ = np.nonzero(sky > 0.05)
    y0_, y1_ = int(ys_.min()), int(ys_.max()) + 1
    x0_, x1_ = int(xs_.min()), int(xs_.max()) + 1
    sk = cv2.GaussianBlur(sky[y0_:y1_, x0_:x1_].astype(np.float32), (0, 0), 0.8)
    lab = cv2.cvtColor(np.clip(img[y0_:y1_, x0_:x1_], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L_, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    # real sky is smooth; blinds and frosted glass lit by the sky are bluish too but striped or
    # textured, and the editor keeps them white/neutral, so they are left alone
    sc_ = max(1.0, img.shape[1] / 3000.0)
    tx_ = cv2.blur(np.abs(L_ - cv2.GaussianBlur(L_, (0, 0), 1.5 * sc_)), (int(9 * sc_) | 1,) * 2)
    sk = sk * np.clip((3.0 - tx_) / 1.5, 0, 1)
    sel = sk > 0.5
    before = np.median(lab[sel], 0) if sel.any() else None
    C = np.hypot(a_, b_)
    hue = np.arctan2(b_, a_)
    th = np.deg2rad(-118.0)                       # clear-sky blue (between cyan -135 and violet -95)
    hue_n = hue + 0.85 * np.angle(np.exp(1j * (th - hue)))
    Cn = np.clip(C * 1.25, 24.0, 40.0)
    lift = float(np.clip(66.0 - before[0], 0, 8)) if before is not None else 0.0
    Ln = L_ + lift
    Ln = np.where(Ln > 82, 82 + 0.35 * (Ln - 82), Ln)
    lab[..., 0] = L_ + sk * (Ln - L_)
    lab[..., 1] = a_ + sk * (Cn * np.cos(hue_n) - a_)
    lab[..., 2] = b_ + sk * (Cn * np.sin(hue_n) - b_)
    out = img.copy()
    out[y0_:y1_, x0_:x1_] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    if before is not None:
        after = np.median(lab[sel], 0)
        _wlog(f'window sky: {100 * float(sel.mean()) * (y1_ - y0_) * (x1_ - x0_) / (img.shape[0] * img.shape[1]):.2f}% of frame, '
              f'Lab median {np.round(before).tolist()} -> {np.round(after).tolist()}')
    return out


def _pop(img, clarity=0.38, vib=0.30, warm=1.0, strip=512):
    """HSH finishing pass: colour balance, definition (clarity) and vibrance.
    - vibrance: muted colours (wood, cushions, foliage in shade) gain the most; already strong
      colours (sky, bright leaves) are held back so nothing turns neon
    - warmth: mid-tones get a touch of warm balance (wood, brick, skin of the house); whites stay white
    - clarity: mid-scale local contrast with an edge-aware base, so texture pops without halos"""
    h, w = img.shape[:2]
    sw = 1000; sh = int(round(sw * h / w))
    Ls = cv2.cvtColor(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0] / 100
    base = _gf(Ls, Ls, max(4, sw // 60), 4e-3)
    base = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.empty_like(img)
    for y0 in range(0, h, strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        mid = np.clip(L / 25, 0, 1) * np.clip((92 - L) / 15, 0, 1)
        det = L - base[y0:y0 + strip] * 100
        L = L + clarity * mid * np.clip(det, -12, 12)
        C = np.hypot(a, b)
        g = 1 + vib * np.clip(1 - C / 38, 0, 1) - 0.12 * np.clip((C - 42) / 20, 0, 1)
        a = a * g; b = b * g
        wm = warm * mid * np.clip((82 - L) / 15, 0, 1) * np.clip((C - 4) / 6, 0, 1)   # colours only; whites stay clean
        a = a + 0.6 * wm; b = b + 2.0 * wm
        lab[..., 0], lab[..., 1], lab[..., 2] = np.clip(L, 0, 100), a, b
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


_WIN_LM = [float(x) for x in os.environ.get('HSH_WIN_LM', '0.65,0.20').split(',')]
_WIN_VDARK = float(os.environ.get('HSH_WIN_VDARK', '0.45'))
_WIN_GRID_W = [float(x) for x in os.environ.get('HSH_WIN_GRID_W', '0.90,0.07').split(',')]
WINDOW_MODE = os.environ.get('HSH_WINDOW_MODE', 'blend')     # 'blend' = editor-style layers, 'pull' = update 17/18


def _window_blend(img, frames, rad, lin=None):
    """Editor-style window blend (how Raj works in Photoshop): the bright exposure is the room,
    a darker exposure is layered on top inside the windows through a soft luminosity mask
    (only where the bright frame is blown). Shutter slats, sky and street all come straight from
    that darker frame, exactly as the camera saw them; plants, lamps and furniture standing in
    front of the glass (AI labels) keep the bright frame."""
    _window_pull.mask = None; _window_pull.open = None; _window_pull.sky = None
    base = frames[0]
    h, w = base.shape[:2]
    sw = 1500; sh = int(round(sw * h / w))
    b_s = cv2.resize(base.max(2), (sw, sh), interpolation=cv2.INTER_AREA)
    R = cv2.resize(rad, (sw, sh), interpolation=cv2.INTER_AREA)
    Rm = float(np.median(R))
    ai = _scene_labels(img, sw, sh)
    det_nb = None
    if ai is None:
        _wlog('blend: AI model not available -> strict rules (only bright, detailed windows)')
        m_ = cv2.resize(frames[-1].max(2), (sw, sh), interpolation=cv2.INTER_AREA)
        m_ = m_ / max(float(np.percentile(m_, 99)), 1e-6)
        det_nb = cv2.blur(np.abs(m_ - cv2.GaussianBlur(m_, (0, 0), 1.5)), (15, 15)) / np.maximum(cv2.blur(m_, (15, 15)), 0.05)
    # 1) window regions: blown in the bright frame, well above room brightness, and (if the AI
    #    is available) recognised as window / outside view
    blown = (cv2.GaussianBlur(b_s, (0, 0), 2) > 0.85) & (R > 2.5 * Rm)
    kj = max(3, sw // 100) | 1
    cand = cv2.morphologyEx(blown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kj, kj), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cand)
    region = np.zeros((sh, sw), np.uint8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < sw * sh * 0.0008:
            continue
        sel = lab_ == i
        if ai is not None:
            share = float((ai[0][sel] > 0.35).mean())
            if share < 0.25:
                _wlog(f'blend: bright area at ({st[i, 0]},{st[i, 1]}) not a window (AI {share:.2f}) -> room exposure')
                continue
        else:
            # no AI: a blown white ceiling or wall is smooth and only a few times brighter than
            # the room; a real window is much brighter and full of detail in a darker frame
            d_ = float(det_nb[sel].mean()); r_ = float(np.median(R[sel])) / max(Rm, 1e-6)
            if d_ < 0.045 or r_ < 5:
                _wlog(f'blend: bright area at ({st[i, 0]},{st[i, 1]}) skipped without AI (detail {d_:.3f}, x{r_:.1f} room)')
                continue
        region[sel] = 1
    if region.sum() == 0:
        _wlog('blend: no windows')
        return img
    if ai is not None:
        # only the part the AI sees as window / outside (not the sunlit wall or cabinet next to it)
        aiw = cv2.dilate((ai[0] > 0.3).astype(np.uint8), np.ones((5, 5), np.uint8))
        region = region & aiw
    region = cv2.dilate(region, np.ones((3, 3), np.uint8))
    # whole glass, like the editor: he takes the entire window from the darker photo, not only
    # the parts that are blown out in the bright one (that left a patchwork of room/window)
    # the panes are where the bright frame is blown; closing with a large kernel joins the panes
    # across shaded parts of the view (trees, walls outside) without growing past the outer edge
    kc = max(5, sw // 14) | 1
    glass = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kc, kc)))
    ff = glass.copy(); msk = np.zeros((sh + 2, sw + 2), np.uint8)
    cv2.floodFill(ff, msk, (0, 0), 1)
    glass = glass | (1 - ff)
    glass_pre = glass.copy()
    if ai is not None:
        glass = glass & cv2.dilate((ai[0] > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8))
    glass = (glass | region).astype(np.uint8)
    if _WIN_SIMPLE:
        # windows are straight-edged: each pane is its convex outline (the AI's coarse, blocky
        # edge and dark trees in the view no longer cut holes or steps into the glass)
        # (outline from the glass before the AI trim: the AI's coarse edge cut panes diagonally;
        # only panes the AI confirmed are used)
        ng, lg_, stg, _ = cv2.connectedComponentsWithStats((glass_pre | region).astype(np.uint8))
        ok_ = set(np.unique(lg_[glass > 0]).tolist()) - {0}
        hull = np.zeros_like(glass)
        for i_g in range(1, ng):
            if stg[i_g, cv2.CC_STAT_AREA] < sw * sh * 0.0008 or i_g not in ok_:
                continue
            cnts, _ = cv2.findContours((lg_ == i_g).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
        # not over the dark window frame / wall the hull may bridge: only where the bright frame is light
        if ai is not None:
            # the AI's window area touching a pane belongs to it too (a shade's upper part that is
            # not blown in the bright frame), squared off to its outline
            aw = (ai[0] > 0.5).astype(np.uint8)
            na, la_, sta, _ = cv2.connectedComponentsWithStats(aw)
            touch = set(np.unique(la_[hull > 0]).tolist()) - {0}
            for i_a in touch:
                cnts, _ = cv2.findContours((la_ == i_a).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
        hull = hull & (cv2.GaussianBlur(b_s, (0, 0), 1.5) > 0.45).astype(np.uint8)
        hull = cv2.morphologyEx(hull, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        hull = (hull | glass).astype(np.uint8)   # used only for panes that show a view (below)
    else:
        hull = glass
    _wlog(f'blend: whole glass {100 * float(glass.mean()):.2f}% of frame (blown part {100 * float(region.mean()):.2f}%)')
    out_sc = (getattr(_scene_kind, 'last', None) or {}).get('outdoor', 1.0)
    if glass.mean() > _WIN_MAXGLASS and out_sc < 0.05:
        # a third of the frame 'glass' while the scene check sees no outdoors: it's a bright room
        # (a foyer shot from the open front door, 5811 Woodman P4774599), not windows. Taking it
        # from the dark photo made a black door and blotchy carpet
        _wlog(f'blend: {100 * float(glass.mean()):.0f}% of the frame would be window but the scene shows no outdoors -> no window pull')
        _window_pull.mask = None
        return img
    # 2) the window layer: brightest darker frame whose windows are (almost) not clipped
    best, best_i = frames[-1], len(frames) - 1
    for i_f, f in enumerate(frames[1:], 1):
        vv_ = cv2.resize(f.max(2), (sw, sh), interpolation=cv2.INTER_AREA)[region > 0]
        clip_ = float((vv_ > 0.97).mean())
        _wlog(f'blend: frame {i_f} window clipped {100 * clip_:.1f}%')
        # clipped pixels in this frame are sunlit white slats / frames: fine (they render white);
        # what matters is that the sky and the view are not clipped
        if clip_ < _WIN_CLIPMAX:
            best, best_i = f, i_f
            break
    _wlog(f'blend: window layer = frame {best_i} of {len(frames)}')
    fs = cv2.resize(best, (sw, sh), interpolation=cv2.INTER_AREA).mean(2)[region > 0]
    # exposure of the layer: the view's mid-tones at a normal photo level, highlights not pushed
    k = min(float(os.environ.get("HSH_WIN_MID", "0.42")) / max(float(np.percentile(fs, 50)), 1e-4), 1.3 / max(float(np.percentile(fs, 97)), 1e-4))
    # a view that is partly clipped (sunlit white walls, stucco) must not be pulled down: clipped
    # white would turn flat gray
    if clip_ > 0.08:
        k = max(k, 0.95)
    k = float(np.clip(k, 0.4, 4.0))
    # window grids and frames: thin straight dark lines in the window layer (backlit mullions).
    # The editor keeps them white from the room exposure; the view shows only between them.
    vs = cv2.resize(best, (sw, sh), interpolation=cv2.INTER_AREA).mean(2).astype(np.float32) * k
    vs = np.sqrt(np.clip(vs, 0, 1))
    Lk = max(15, sw // 40)
    grid = np.zeros((sh, sw), np.float32)
    for ker in (np.ones((1, Lk), np.uint8), np.ones((Lk, 1), np.uint8)):
        bh = cv2.morphologyEx(vs, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        line = cv2.morphologyEx(bh, cv2.MORPH_OPEN, ker)          # only long straight dark runs survive
        grid = np.maximum(grid, line)
    grid = np.clip((grid - 0.06) / 0.08, 0, 1) * (region > 0)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
    _wlog(f'blend: window grid/frame lines kept white: {100 * float((grid > 0.5).sum()) / max(1, int(region.sum())):.1f}% of window')
    grid_f = cv2.resize(cv2.GaussianBlur(grid, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_LINEAR)
    # 3) masks at full resolution
    reg_f = cv2.resize(cv2.GaussianBlur(region.astype(np.float32), (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    solid = cv2.erode(glass, np.ones((3, 3), np.uint8)).astype(np.float32)
    solid_f = cv2.resize(cv2.GaussianBlur(solid, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    rr_ = max(3, sw // 70) | 1
    ring_ = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rr_, rr_))).astype(np.float32)
    ring_f = cv2.resize(cv2.GaussianBlur(ring_, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    # whole-pane mode only for panes that show the view; panes covered by white blinds (plain
    # gray in the darker layer) keep the pixel-by-pixel rules that keep the slats white
    simple_ = np.zeros((sh, sw), np.float32)
    if _WIN_SIMPLE:
        lay_s = cv2.resize(best, (sw, sh), interpolation=cv2.INTER_AREA) * k
        lmx_ = lay_s.max(2); lmn_ = lay_s.min(2)
        sat_ = (lmx_ - lmn_) / np.maximum(lmx_, 1e-3)
        view_s = (sat_ > 0.15) & (lmx_ > 0.05)          # coloured view: sky, trees, street
        ngp, lgp, stp, _ = cv2.connectedComponentsWithStats(hull)
        for i_g in range(1, ngp):
            selg = lgp == i_g
            fr_v = float(view_s[selg].mean())
            x_, y_, ww_, hh_, ar_ = stp[i_g]
            # thin strips (frosted clerestory glass, transoms) are not views: keep the old rules
            if min(ww_, hh_) < 0.06 * sh or ar_ < sw * sh * 0.004:
                fr_v = 0.0
            if fr_v > _WIN_VIEWFRAC:
                simple_[selg] = 1
            _wlog(f'blend: pane {i_g}: {100 * fr_v:.0f}% coloured view -> ' + ('whole pane' if fr_v > _WIN_VIEWFRAC else 'blinds rules'))
    simple_ = simple_ * cv2.erode(hull, np.ones((3, 3), np.uint8))
    simple_f = cv2.resize(cv2.GaussianBlur(simple_, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    ind_f = None
    if ai is not None:
        ind_ = np.clip((ai[1] - 0.35) / 0.3, 0, 1) * np.clip((0.75 - ai[0]) / 0.3, 0, 1)
        ind_f = cv2.resize(ind_.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = np.empty((h, w), np.float32)
    out = np.empty_like(img)
    sig = max(1.0, w / 3000.0)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        p0 = max(0, y0 - 16); p1 = min(h, y1 + 16)
        bmax = base[p0:p1].max(2)
        # luminosity mask: only where the bright frame is (nearly) blown
        lm = np.clip((bmax - _WIN_LM[0]) / _WIN_LM[1], 0, 1).astype(np.float32)
        lm = cv2.GaussianBlur(lm, (0, 0), sig)[y0 - p0:y0 - p0 + (y1 - y0)]
        vdark = np.clip((0.06 - (best[y0:y1] * k).mean(2)) / 0.04, 0, 1) * np.clip((0.97 - base[y0:y1].max(2)) / 0.05, 0, 1)
        # ... but only real dark objects (dark in the bright frame too); backlit black window frames are
        # flared gray there and must come from the darker layer (black, like the editor)
        vdark = vdark * np.clip((_WIN_VDARK - bmax[y0 - p0:y0 - p0 + (y1 - y0)]) / 0.15, 0, 1)
        # grid lines keep the room exposure only where they are white there (white mullions);
        # black frames are gray/hazy in the bright frame, so they come from the darker layer
        gw = np.clip((cv2.GaussianBlur(bmax, (0, 0), sig)[y0 - p0:y0 - p0 + (y1 - y0)] - _WIN_GRID_W[0]) / _WIN_GRID_W[1], 0, 1)
        # backlit black bars flare to white in the bright frame; the dark bracket tells the truth:
        # a bar that is dark there is a black bar and comes from the dark bracket (black, like Raj)
        dl = np.sqrt(np.clip(cv2.GaussianBlur((best[p0:p1] * k).mean(2), (0, 0), sig), 0, 1))[y0 - p0:y0 - p0 + (y1 - y0)]
        gw = gw * np.clip((dl - 0.45) / 0.15, 0, 1)
        sf = solid_f[y0:y1]
        # white trim/sashes between the panes are properly exposed (not blown), light and neutral
        # in the bright frame: they stay from the room photo (white), only real view is replaced
        bb = base[y0:y1]
        bmx = bb.max(2); bmn = bb.min(2)
        trim = np.clip((bmx - 0.55) / 0.1, 0, 1) * np.clip((0.97 - bmx) / 0.03, 0, 1) * np.clip((0.10 - (bmx - bmn) / np.maximum(bmx, 1e-3)) / 0.05, 0, 1)
        trim = cv2.GaussianBlur(trim.astype(np.float32), (0, 0), sig)
        sf = sf * (1 - trim * (1 - reg_f[y0:y1]))
        lm = np.maximum(lm * reg_f[y0:y1], sf)
        vdark = vdark * (1 - sf)
        mm = lm * (1 - grid_f[y0:y1] * gw) * (1 - vdark)
        nc = getattr(_window_blend, 'noclip', None)
        if nc is not None and nc.shape[:2] == (h, w):
            mm = mm * (1 - nc[y0:y1])   # sensor-white (one-shot) pixels: no data, sky fill later
        if ind_f is not None:
            mm = mm * (1 - ind_f[y0:y1])
        # frame ring: dark window frames right around the glass (flared gray in the bright frame,
        # black in the dark bracket) take the dark bracket; white walls/trim never do
        rb = (best[y0:y1] * k).mean(2)
        fr = ring_f[y0:y1] * np.clip((0.10 - rb) / 0.06, 0, 1) * np.clip((0.75 - base[y0:y1].max(2)) / 0.15, 0, 1)
        mm = np.maximum(mm, fr)
        # never paint a properly exposed light wall / white trim / white door dark: outside the
        # blown glass, where the room photo is light and the darker layer would be dark, the room
        # photo stays (that was the black blotches around windows and on white doors)
        bmx2 = base[y0:y1].max(2)
        prot = np.clip((bmx2 - 0.45) / 0.15, 0, 1) * np.clip((0.40 - rb) / 0.15, 0, 1) * (1 - reg_f[y0:y1])
        # ... and inside the blown area too, when the darker layer shows a plain gray (no colour):
        # that is a white wall/door/trim that was glaring, not the view (which has colour or is
        # bright: sky, trees, lit blinds)
        lay = best[y0:y1] * k
        lmx = lay.max(2); lmn = lay.min(2)
        neut = np.clip((0.16 - (lmx - lmn) / np.maximum(lmx, 1e-3)) / 0.06, 0, 1)
        # (mid-gray only: very dark bars are real black frames, bright neutrals are lit blinds/glass)
        prot = np.maximum(prot, neut * np.clip((0.62 - rb) / 0.1, 0, 1) * np.clip((rb - 0.08) / 0.05, 0, 1)
                          * np.clip((bmx2 - 0.6) / 0.2, 0, 1))
        prot = cv2.dilate(prot.astype(np.float32), np.ones((5, 5), np.uint8))
        prot = cv2.GaussianBlur(prot, (0, 0), sig * 2)
        mm = mm * (1 - np.clip(prot * 1.3, 0, 1))
        if _WIN_SIMPLE:
            # like the editor: the whole glass comes from the darker layer through one soft mask
            # (no pixel-by-pixel switching inside the window, which left blocky patches and
            # outlines); the extra rules above still apply around the glass
            core_ = cv2.GaussianBlur(simple_f[y0:y1], (0, 0), 2 * sig)
            if ind_f is not None:   # desks, monitors and plants in front of the glass stay
                # (not where the room photo is blown out: an object inside the room is never
                # blown, so there the AI has mistaken the tree outside for an indoor plant)
                # inside a pane with a view, only dark things in the room photo (monitors, chairs,
                # frames) are in front of the glass; the light, washed-out tree outside is view
                dark_ = cv2.GaussianBlur(np.clip((0.5 - base[y0:y1].max(2)) / 0.2, 0, 1).astype(np.float32), (0, 0), sig)
                core_ = core_ * (1 - ind_f[y0:y1] * dark_)
            mm = np.maximum(mm * (1 - core_), core_)
        m[y0:y1] = mm
        # window layer, rendered like a normal photo of that exposure
        x = best[y0:y1] * k
        Y = np.maximum(x.mean(2), 1e-7)
        Yt = Y * (1 + Y / 4.0) / (1 + Y) * 1.25            # soft shoulder, sky keeps its colour
        v = np.clip(_srgb_gamma(np.clip(x * (Yt / Y)[..., None], 0, 1)), 0, 1)
        Yv = v.mean(2, keepdims=True)
        v = np.clip(Yv + (v - Yv) * 1.25, 0, 1)                  # colour, like Raj
        # editor's curve on the window layer: deeper mid-tones and shadows (street, trees, roofs
        # get contrast and colour), whites stay white (slats, frames)
        Yv = np.maximum(v.mean(2, keepdims=True), 1e-4)
        Yc = np.interp(Yv, [0, 0.25, 0.5, 0.75, 0.9, 1.0], [0, 0.17, 0.41, 0.70, 0.88, 1.0])
        v = np.clip(v * (Yc / Yv), 0, 1)
        Yv = v.mean(2, keepdims=True)
        v = np.clip(Yv + (v - Yv) * 1.15, 0, 1)
        out[y0:y1] = img[y0:y1] * (1 - mm[..., None]) + v * mm[..., None]
    _wlog(f'blend: window layer covers {100 * float((m > 0.5).mean()):.2f}% of frame, gain {k:.2f}')
    if _WIN_FIN > 0:
        out = _window_finish(out, np.maximum(region, glass), sw, sh, w, h, flat=simple_f if _WIN_SIMPLE else None)
    _window_pull.mask = m
    _window_pull.open = reg_f
    if lin is not None:
        sky = np.zeros((h, w), np.float32)
        for y0 in range(0, h, 512):
            L_ = lin[y0:y0 + 512]
            r_, g_, b_ = L_[..., 0], L_[..., 1], L_[..., 2]
            Yl = np.maximum(L_.mean(2), 1e-7)
            blue = np.clip((b_ / np.maximum(r_, 1e-7) - 1.15) / 0.25, 0, 1) * (b_ >= g_)
            bright = np.clip((Yl / max(Rm, 1e-6) - 3.0) / 3.0, 0, 1)
            sky[y0:y0 + 512] = blue * bright * m[y0:y0 + 512]
        _window_pull.sky = sky
    return out


_WIN_FIN = float(os.environ.get('HSH_WIN_FIN', '1.0'))
_WIN_SIMPLE = os.environ.get('HSH_WIN_SIMPLE', '1') == '1'
_WIN_MAXGLASS = float(os.environ.get('HSH_WIN_MAXGLASS', '0.25'))
_WIN_CLIPMAX = float(os.environ.get('HSH_WIN_CLIPMAX', '0.25'))
_WIN_VIEWFRAC = float(os.environ.get('HSH_WIN_VIEWFRAC', '0.5'))
_WIN_HAZE = [float(x) for x in os.environ.get('HSH_WIN_HAZE', '0.85,0.25').split(',')]
_WIN_SAT = float(os.environ.get('HSH_WIN_SAT', '0.8'))
_WIN_CLAR = float(os.environ.get('HSH_WIN_CLAR', '0.9'))


def _window_finish(out, region, sw, sh, w, h, flat=None):
    """Editor-style finish on the windows: a real black point (black frames and mullions go black
    instead of hazy gray), deeper mid-tones and more colour in the view. Highlights stay as they
    are, so the white wall around the window is not touched."""
    r = max(3, sw // 60) | 1
    ring = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    Wa = cv2.resize(cv2.GaussianBlur(ring.astype(np.float32), (0, 0), r / 4), (w, h), interpolation=cv2.INTER_LINEAR)
    Wc = cv2.resize(cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)
    small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA).mean(2)[ring > 0]
    if small.size < 100:
        return out
    b = float(np.clip(np.percentile(small, 1.5), 0.0, 0.10)) * _WIN_FIN
    md = (b + 0.85) / 2
    xs = [0.0, b, md, 0.85, 1.0]
    ys = [0.0, 0.6 * b, md - 0.05 * _WIN_FIN, 0.85, 1.0]
    # local haze map (dark-channel style): glare through glass lifts the darkest colour channel
    # everywhere in the view. Small dark details (letters on the glass, bars) are skipped by
    # taking a low percentile over blocks instead of the darkest pixel.
    osm = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
    dch = osm.min(2)
    bs = max(5, sw // 50) | 1
    loc = cv2.morphologyEx(dch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    loc = cv2.blur(cv2.erode(loc, np.ones((bs // 2 | 1, bs // 2 | 1), np.uint8)), (bs, bs))
    loc = cv2.GaussianBlur(loc, (0, 0), bs / 2)
    hzm = np.clip(loc * _WIN_HAZE[0], 0, _WIN_HAZE[1]) * _WIN_FIN
    hzm_f = cv2.resize(hzm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    core = osm.mean(2)[cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0]
    hz = float(np.median(hzm[region > 0])) if core.size > 100 else 0.0
    if flat is not None:
        # whole panes (one real photo through the glass): one even haze value per pane. The
        # block-by-block map left light and dark patches there (a pale square over a tree seen
        # through a shade, blocky blue around it)
        fl_s = cv2.resize(flat.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        nfl, lfl = cv2.connectedComponents((fl_s > 0.5).astype(np.uint8))
        const_ = hzm.copy()
        for i_f in range(1, nfl):
            sel_f = lfl == i_f
            const_[sel_f] = float(np.median(hzm[sel_f]))
        const_ = cv2.GaussianBlur(cv2.dilate(const_ * (fl_s > 0.5), np.ones((5, 5), np.uint8)), (0, 0), 2)
        hzm_f = hzm_f * (1 - flat) + cv2.resize(const_, (w, h), interpolation=cv2.INTER_LINEAR) * flat
    # after dehazing, open the highlights back up so the view keeps its brightness (Raj's views
    # are bright and punchy, not darkened): view p97 -> about L 88
    p97 = float(np.percentile(core, 97)) if core.size > 100 else 0.9
    wg = float(np.clip(0.88 / max((p97 - hz) / max(1 - hz, 1e-3), 1e-3), 1.0, 1.6))
    _wlog(f'blend: window finish black point {b:.2f}, view haze {hz:.2f}')
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        x = out[y0:y1]
        Y = np.maximum(x.mean(2, keepdims=True), 1e-4)
        Yn = np.interp(Y, xs, ys).astype(np.float32)
        z = np.clip(x * (Yn / Y), 0, 1)
        Yz = z.mean(2, keepdims=True)
        wc = Wc[y0:y1, :, None]
        if hz > 0.01:
            # dehaze the view: glare through the glass lifts its blacks; pull them back down
            Yh = z.mean(2, keepdims=True)
            hl = hzm_f[y0:y1, :, None]
            Yd = np.clip((Yh - hl) / (1 - hl), 0, 1)
            Yd = Yd * wg
            Yd = np.where(Yd > 0.85, 0.85 + 0.15 * (1 - np.exp(-(Yd - 0.85) / 0.15)), Yd)
            Yd = Yh + (Yd - Yh) * wc * np.clip((0.97 - Yh) / 0.06, 0, 1)
            z = np.clip(z * (Yd / np.maximum(Yh, 1e-4)), 0, 1)
            Yz = z.mean(2, keepdims=True)
        if flat is not None:
            # whole panes: keep the black point and dehaze, but no per-pixel colour push (it
            # painted blocky blue sky around trees and left them as pale patches)
            wc = wc * (1 - np.clip(flat[y0:y1, :, None], 0, 1))
        sat = 1 + _WIN_SAT * _WIN_FIN * wc
        z = np.clip(Yz + (z - Yz) * sat, 0, 1)
        # sky through glass reads teal (green too high): turn it toward a clean blue
        r_, g_, b_ = z[..., 0], z[..., 1], z[..., 2]
        cy = ((b_ > g_) & (g_ > r_)).astype(np.float32) * wc[..., 0]
        z[..., 1] = g_ - 0.30 * _WIN_FIN * (g_ - r_) * cy
        # crisp view: local contrast (clarity) on the glass only
        Yz = z.mean(2)
        bl = cv2.GaussianBlur(Yz, (0, 0), max(2.0, w / 600))
        dY = (Yz - bl) * _WIN_CLAR * _WIN_FIN * wc[..., 0]
        z = np.clip(z + dY[..., None], 0, 1)
        a = Wa[y0:y1, :, None]
        out[y0:y1] = x * (1 - a) + z * a
    return out


# Vanessa's finishing pass (Photoshop on update 20, front exterior): contrast +10, vibrance +10.
# Measured on her before/after: L* quantiles in -> out, and ~14% more colour (a bit more on
# muted colours, less on already strong ones).
_VAN_L_IN = [0, 5.9, 10.6, 23.5, 38.8, 48.6, 56.1, 63.9, 83.5, 91.4, 100]
_VAN_L_OUT = [0, 3.1, 7.5, 21.2, 36.5, 47.1, 53.3, 60.8, 81.2, 89.4, 100]
_FIN_EXT = float(os.environ.get('HSH_FINISH_EXT', '1.0'))
_FIN_INT = float(os.environ.get('HSH_FINISH_INT', '0.9'))


def _contrast_vibrance(img, strength=1.0, strip=512):
    if strength <= 0:
        return img
    xs = np.array(_VAN_L_IN, np.float32); ys = np.array(_VAN_L_OUT, np.float32)
    ys = xs + strength * (ys - xs)
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], strip):
        lab = cv2.cvtColor(np.clip(img[y0:y0 + strip], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        C = np.hypot(a, b)
        g = 1 + strength * (0.17 - 0.06 * np.clip((C - 15) / 45, 0, 1))      # vibrance: muted colours gain most
        g = np.where(C < 4, 1 + (g - 1) * C / 4, g)                         # whites and greys stay neutral
        lab[..., 0] = np.interp(L, xs, ys)
        lab[..., 1] = a * g; lab[..., 2] = b * g
        out[y0:y0 + strip] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def _rebuild_clipped_colour(lin, cap=None, strip=512):
    """Highlight recovery for single RAWs. Each colour channel clips at its own level; where one
    channel is blown (usually blue on sunlit cream stucco) the colour turns yellow-green. Rebuild
    only the blown channel from the channels that still hold the texture, using that surface's
    own colour ratio from nearby pixels that are not blown. Texture and brightness stay."""
    h, w = lin.shape[:2]
    caps = [float(np.percentile(lin[::4, ::4, c], 99.99)) for c in range(3)]
    clipped = [c for c in range(3) if float((lin[::4, ::4, c] >= 0.995 * caps[c]).mean()) > 0.0005]
    if not clipped or len(clipped) == 3:
        return lin
    others = [c for c in range(3) if c not in clipped]
    sw = max(64, w // 6); sh = max(64, h // 6)
    sm = cv2.resize(lin, (sw, sh), interpolation=cv2.INTER_AREA)
    So = np.maximum(sm[..., others].sum(2), 1e-6)
    good = np.ones((sh, sw), bool)
    for c in clipped:
        good &= sm[..., c] < 0.85 * caps[c]
    good &= So > np.percentile(So, 60)                       # bright surfaces only
    if good.mean() < 0.002:
        return lin
    sig = max(3.0, sw / 50.0)
    g = good.astype(np.float32)
    den = cv2.GaussianBlur(g, (0, 0), sig) + 1e-4
    ks = {}
    for c in clipped:
        r = sm[..., c] / So
        k = cv2.GaussianBlur(r * g, (0, 0), sig) / den
        k[den < 0.01] = float(np.median(r[good]))
        ks[c] = cv2.resize(k.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = lin.copy()
    n_fix = 0
    for y0 in range(0, h, strip):
        L_ = out[y0:y0 + strip]
        S = L_[..., others].sum(2)
        for c in clipped:
            est = S * ks[c][y0:y0 + strip]
            wgt = np.clip((L_[..., c] / caps[c] - 0.90) / 0.08, 0, 1)
            n_fix += int((wgt > 0.5).sum())
            L_[..., c] = L_[..., c] * (1 - wgt) + np.maximum(est, L_[..., c]) * wgt
    _wlog(f'highlight recovery: channel(s) {clipped} rebuilt on {100 * n_fix / (h * w):.1f}% of the photo')
    return out


def _scene_kind(frames, items):
    """'exterior' or 'interior'. Decided by the AI from what is in the picture (a ceiling vs sky),
    because shutter speed alone fails: some photographers shoot sunny rooms at 1/320-1/2500 s.
    Falls back to the shutter-speed rule when the AI isn't available."""
    fallback = 'exterior' if _is_exterior(items) else 'interior'
    net = _seg_load()
    if net is None:
        return fallback, {}
    global _seg_net
    try:
        f = frames[len(frames) // 2]
        h, w = f.shape[:2]
        W = 768; H = max(32, int(round(h * W / w / 32)) * 32)
        x = cv2.resize(np.clip(f, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        net.setInput(np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32))
        lab = net.forward()[0].argmax(0)
        _seg_net = None; del net; gc.collect()
        share = lambda ids: float(np.isin(lab, ids).mean())
        sh = {'ceiling': share([5]), 'sky': share([2]), 'floor': share([3, 28]),
              'outdoor': share([2, 1, 25, 4, 9, 6, 11, 13, 29, 72, 109, 21, 26, 60, 128, 16, 68, 46, 52, 94, 32, 20])}
        drone = any('dji' in str(it.get('make') or '').lower() or os.path.basename(str(it.get('path', ''))).upper().startswith('DJI_') for it in items)
        if sh['ceiling'] >= 0.10:
            kind = 'interior'                       # a real ceiling (big windows can show some sky)
        elif drone:
            # drone photo with no real ceiling: outdoors (a straight-down roof shot shows no sky
            # and its white roof read as a room; the room path then painted sky into the roof)
            kind = 'exterior'
        elif sh['sky'] >= 0.05 or sh['outdoor'] >= 0.35:
            kind = 'exterior'                       # covered patios / pergolas read as a little 'ceiling'
        elif sh['ceiling'] >= 0.02 or sh['outdoor'] < 0.10:
            kind = 'interior'                       # tight rooms (bathrooms) show little ceiling
        elif sh['outdoor'] >= 0.25:
            # no ceiling at all and a quarter of the frame outdoors: a shaded porch / front door
            # close-up shot at a slow shutter (5811 Woodman P4774597). Treated as a room, its sunlit
            # tree and railings were cut out as 'windows' (dark blocks, blue rails)
            kind = 'exterior'
        else:
            kind = fallback
        _scene_kind.last = sh
        print(f"[ai] scene: {kind} (ceiling {sh['ceiling']:.2f}, sky {sh['sky']:.2f}, outdoor {sh['outdoor']:.2f}; shutter rule said {fallback})", flush=True)
        return kind, sh
    except Exception as e:
        print('[ai] scene check failed (' + str(e) + '); using the shutter-speed rule', flush=True)
        _seg_net = None
        return fallback, {}


def _view_wb(img, wm, strength=0.85):
    """The outside view is lit by daylight, not by the room's light: after the room's white balance
    it comes out blue. Neutralise it on its own light-neutral surfaces (white houses, garage doors,
    concrete), the way an editor balances the window layer separately."""
    h, w = img.shape[:2]
    sw = 1000; sh = int(round(sw * h / w))
    s = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(np.clip(wm, 0, 1).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.7
    if ms.sum() < 300:
        return img
    lab = cv2.cvtColor(np.clip(s, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    sel = ms & (L > np.percentile(L[ms], 55)) & (L < 97) & (C < np.percentile(C[ms], 40))
    if sel.sum() < 100:
        return img
    ref = s[sel].mean(0)
    g = ref.mean() / np.maximum(ref, 1e-4)
    g = 1 + strength * (np.clip(g, 0.7, 1.4) - 1)
    g = g * np.array([1.02, 1.0, 0.95])        # daylight views read slightly warm in HSH finals, never blue
    g = (g / g.mean()).astype(np.float32)
    _wlog(f'view white balance: gains {np.round(g, 3).tolist()} on {int(sel.sum())} neutral view pixels')
    m3 = np.clip(wm, 0, 1)[..., None].astype(np.float32)
    out = np.empty_like(img)
    for y0 in range(0, h, 512):
        out[y0:y0 + 512] = img[y0:y0 + 512] * (1 - m3[y0:y0 + 512]) + np.clip(img[y0:y0 + 512] * g, 0, 1) * m3[y0:y0 + 512]
    return out



# ---------------------------------------------------------------------------------------------
# Photoshop / Lightroom style merge: the brackets are merged into one linear image (like the
# HDR DNG) and an edge-aware Highlights/Shadows step (local Laplacian filter, Paris/Hasinoff/
# Kautz, Adobe 2011) fits it to the screen. No window cutting or pasting: window views keep the
# colour that is in the merge and frames stay clean.
# ---------------------------------------------------------------------------------------------
def _llf_gpyr(I,n):
    p=[I]
    for _ in range(n-1): p.append(cv2.pyrDown(p[-1]))
    return p
def _llf_lpyr(I,n):
    g=_llf_gpyr(I,n); l=[]
    for i in range(n-1):
        u=cv2.pyrUp(g[i+1],dstsize=(g[i].shape[1],g[i].shape[0])); l.append(g[i]-u)
    l.append(g[-1]); return l
def _llf(L, sigma=1.0, beta=0.25, alpha=1.0, K=12, n=None, RB=0.25):
    """Fast local Laplacian filter (Aubry et al. 2014) on log2 luminance.
    |differences| < sigma = detail (scaled by alpha); larger = edges (compressed by beta)."""
    lo,hi=float(L.min()),float(L.max())
    if n is None: n=max(3,int(np.log2(min(L.shape)))-3)
    G=_llf_gpyr(L,n)
    out=[np.zeros_like(x) for x in G]
    levels=np.linspace(lo,hi,K); step=levels[1]-levels[0]
    for g in levels:
        d=L-g; a=np.abs(d)
        r=np.where(a<sigma, g+np.sign(d)*sigma*(a/sigma)**alpha, g+np.sign(d)*(sigma+(a-sigma)*beta)).astype(np.float32)
        lp=_llf_lpyr(r,n)
        for i in range(n-1):
            w=np.clip(1-np.abs(G[i]-g)/step,0,1)
            out[i]+=w*lp[i]
    out[-1]=G[-1].copy()
    # collapse; residual keeps global range -> compress it too
    res=out[-1]; m=float(np.median(res)); res=m+(res-m)*RB
    o=res
    for i in range(n-2,-1,-1):
        o=cv2.pyrUp(o,dstsize=(out[i].shape[1],out[i].shape[0]))+out[i]
    return o


_ADOBE = os.environ.get('HSH_MERGE_ADOBE', '1') == '1'
_ADOBE_HL = float(os.environ.get('HSH_ADOBE_HL', '0.9'))      # how much bright areas (windows) are pulled down: lower = more
_ADOBE_SIGMA = float(os.environ.get('HSH_ADOBE_SIGMA', '1.2'))  # stops counted as detail (kept), above = edges (compressed)
_ADOBE_VIEW = float(os.environ.get('HSH_ADOBE_VIEW', '0.6'))   # stops a window view sits above the room mid-tone
_ADOBE_VIEWSAT = float(os.environ.get('HSH_ADOBE_VIEWSAT', '0.35'))
_ADOBE_KEEP = float(os.environ.get('HSH_ADOBE_KEEP', '0.9'))   # how much of each view comes back as merged
_ADOBE_RB = float(os.environ.get('HSH_ADOBE_RB', '1.0'))
_ADOBE_GLOWDET = float(os.environ.get('HSH_ADOBE_GLOWDET', '0.06'))
_ADOBE_GLOWFLAT = os.environ.get('HSH_ADOBE_GLOWFLAT', '0') == '1'
_ADOBE_SHARP = float(os.environ.get('HSH_ADOBE_SHARP', '0.4'))
_ADOBE_FINK = float(os.environ.get('HSH_ADOBE_FINK', '0.4'))     # share of the old final contrast/vibrance step
_ADOBE_FINAL = [float(x) for x in os.environ.get('HSH_ADOBE_FINAL', '31,64,77,83').split(',')] if os.environ.get('HSH_ADOBE_FINAL', '31,64,77,83') else None   # L* at 5/25/50/75 %
_ADOBE_RICH = float(os.environ.get('HSH_ADOBE_RICH', '0.7'))
_ADOBE_SH = float(os.environ.get('HSH_ADOBE_SH', '0.35'))     # shadows lift
_ADOBE_AIVIEW = os.environ.get('HSH_ADOBE_AIVIEW', '0') == '1'   # AI window labels added to the views kept as merged
_ADOBE_SCREENSTOPS = float(os.environ.get('HSH_ADOBE_SCREENSTOPS', '0.3'))   # AI window less than this above the room = screened/tinted
_ADOBE_SCREENMID = float(os.environ.get('HSH_ADOBE_SCREENMID', '0.16'))   # linear mid level of a screened view
_ADOBE_EXPO = os.environ.get('HSH_ADOBE_EXPO', '0') == '1'   # final step as an exposure lift (keeps blacks) instead of a fixed-target curve
_ADOBE_EXPO75 = float(os.environ.get('HSH_ADOBE_EXPO75', '78'))   # L* the light walls (75th percentile) go to
_ADOBE_SHOULDER = float(os.environ.get('HSH_ADOBE_SHOULDER', '0.5'))   # linear level where whites start rolling off (Raj keeps whites ~L*82)
_ADOBE_CHROMA = float(os.environ.get('HSH_ADOBE_CHROMA', '1.0'))   # overall colour (Raj's finals are softer than the merge)
_ADOBE_ISVIEWWIDE = os.environ.get('HSH_ADOBE_ISVIEWWIDE', '0') == '1'
_ADOBE_WLGATE = os.environ.get('HSH_ADOBE_WLGATE', '0') == '1'
_ADOBE_SUNSAT = float(os.environ.get('HSH_ADOBE_SUNSAT', '0.12'))   # a bright patch with less colour than this is sunlight on a wall, not a window
_ADOBE_VIEWHL = float(os.environ.get('HSH_ADOBE_VIEWHL', '0.5'))   # extra pull on the brightest part of a view (white sky)
_ADOBE_VIEWCRISP = float(os.environ.get('HSH_ADOBE_VIEWCRISP', '0.5'))   # clarity on the window views
_ADOBE_WHITELIFT = float(os.environ.get('HSH_ADOBE_WHITELIFT', '0.65'))   # whites in shade (tub, shower, trim) lifted towards white
_EXT_SHADOWS = float(os.environ.get('HSH_EXT_SHADOWS', '0'))   # off: Vanessa preferred the exterior as before update 46   # exterior: stops of light added to shaded walls (house in shade)


def _tone_adobe(lin, mid=0.20, work=1500):
    """Highlights down / Shadows up, edge by edge, then display gamma. Returns sRGB 0..1."""
    h, w = lin.shape[:2]
    Y = np.maximum(0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2], 1e-6)
    s = cv2.resize(Y, (work, int(work * h / w)), interpolation=cv2.INTER_AREA)
    k = mid / float(np.percentile(s, 50))
    L = np.log2(s * k).astype(np.float32)
    # sunlight / lens glow on walls (smooth bright patches with no detail): flattened to the
    # surrounding wall before anything else, like an editor painting it out. Squeezed by the
    # highlights step instead, its edge left a dark ring on the wall
    glow_s = np.zeros_like(L)
    L0 = L.copy()
    try:
        room0 = float(np.percentile(L, 75))
        cand = (cv2.GaussianBlur(L, (0, 0), 3) > room0 + 0.35).astype(np.uint8)
        det0 = np.abs(cv2.Laplacian(cv2.GaussianBlur(L, (0, 0), 0.8), cv2.CV_32F, ksize=3))
        kk0 = max(5, work // 60) | 1
        n0, lab0 = cv2.connectedComponents(cand)
        ng = 0
        for i_ in range(1, n0):
            sel = lab0 == i_
            if sel.sum() < L.size * 0.0005:
                continue
            core = cv2.erode(sel.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if core.sum() < 50 or float(np.mean(det0[core])) >= _ADOBE_GLOWDET:
                continue
            ring = (cv2.dilate(sel.astype(np.uint8), np.ones((3 * kk0, 3 * kk0), np.uint8)) > 0) & (cand == 0)
            if ring.sum() < 50:
                continue
            rm = float(np.median(L[ring]))
            blob = cv2.GaussianBlur(cv2.dilate(sel.astype(np.float32), np.ones((kk0, kk0), np.uint8)), (0, 0), kk0 / 2)
            glow_s = np.maximum(glow_s, np.clip(cv2.GaussianBlur(L, (0, 0), 2) - rm, 0, None) * np.clip(blob * 1.5, 0, 1))
            ng += 1
        if ng and _ADOBE_GLOWFLAT:
            L = L - glow_s
            _wlog(f'merge: {ng} sun/lens glow patches flattened to the wall')
    except Exception as e:
        _wlog(f'merge: glow check skipped: {e}')
    Lo = _llf(L, sigma=_ADOBE_SIGMA, beta=_ADOBE_HL, RB=_ADOBE_RB)   # coarsest level not squeezed: that made round grey halos on walls
    Lo = Lo - float(np.percentile(Lo, 50)) + np.log2(mid)
    Lo = Lo + _ADOBE_SH * np.clip((np.log2(mid) - 1 - Lo) / 3, 0, 1)
    # window pull, the editor's way: each window view (much brighter than the room) gets its
    # own exposure so it sits just above the walls, like a Highlights brush on the glass. Edge-
    # aware mask from the merge itself; nothing is cut or pasted
    vm = None
    _tone_adobe.vm = None
    try:
        room = float(np.percentile(L, 75))
        m = np.clip((L - room - 1.0) / 0.8, 0, 1).astype(np.float32)
        kk = max(5, work // 60) | 1
        m = np.maximum(m, cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))))
        m_soft = np.clip(_gf(L, m, max(3, work // 250), 0.02), 0, 1)
        # tight: the soft edge may not spread onto the wall around the glass (that made a dark
        # smudge next to the windows)
        m = np.minimum(m_soft, cv2.dilate(m, np.ones((3, 3), np.uint8)))
        n_, lab_ = cv2.connectedComponents((m > 0.5).astype(np.uint8))
        target = np.log2(mid) + _ADOBE_VIEW
        d = np.zeros_like(L)
        det = np.abs(cv2.Laplacian(cv2.GaussianBlur(L, (0, 0), 0.8), cv2.CV_32F, ksize=3))
        nsun = 0
        nbulb = 0
        for i_ in range(1, n_):
            sel = lab_ == i_
            if sel.sum() < L.size * 0.0005:
                continue
            core = cv2.erode(sel.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            detail = float(np.mean(det[core])) if core.sum() > 50 else 1.0
            if detail < _ADOBE_GLOWDET:
                continue
            # sunlight falling on a white wall or shower glass is bright and textured like a view,
            # but has no colour anywhere in it; every real view has some (sky, trees, a house).
            # Pulled down, those patches turned into grey rectangles on the wall
            _sm0 = cv2.resize(lin, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA)[core]
            _sat0 = _sm0.std(1) / np.maximum(_sm0.mean(1), 1e-6)
            if float(np.percentile(_sat0, 90)) < _ADOBE_SUNSAT:
                nsun += 1
                continue
            # a lit bulb or pendant: small and orange (tungsten / warm LED). Windows are blue,
            # green or neutral. Pulled down, bulbs came out dull grey
            _med = np.median(_sm0, 0)
            if sel.mean() < 0.005 and _med[0] > 1.8 * max(_med[2], 1e-6):
                nbulb += 1
                continue
            if os.environ.get('HSH_VIEWDIAG'):
                _sm = cv2.resize(lin, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA)[core]
                _sat = _sm.std(1) / np.maximum(_sm.mean(1), 1e-6)
                _ys, _xs = np.nonzero(sel)
                print('VIEW', i_, 'area%%=%.2f' % (100 * sel.mean()), 'det=%.3f' % detail, 'sat=%.3f' % float(np.median(_sat)),
                      'sat90=%.3f' % float(np.percentile(_sat, 90)), 'rgb=', np.round(np.median(_sm, 0) / np.median(_sm), 2),
                      'Lmed=%.2f' % float(np.median(L[sel])), 'room=%.2f' % room, 'bbox', _xs.min(), _ys.min(), _xs.max(), _ys.max())
            d[sel] = max(0.0, float(np.median(Lo[sel])) - target)
        d = cv2.GaussianBlur(cv2.dilate(d, np.ones((kk, kk), np.uint8)), (0, 0), kk / 3)
        # only where there is a view: detail (trees, blinds, buildings) or colour (blue sky).
        # Smooth white sun glare on a wall that touches a window is left alone (pulling it down
        # made a dark ring next to the window)
        sm_rgb = cv2.resize(lin, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA)
        sat = sm_rgb.std(2) / np.maximum(sm_rgb.mean(2), 1e-6)
        dmap = cv2.GaussianBlur(det, (0, 0), kk / 2)
        isview = np.maximum(np.clip((dmap - 0.05) / 0.07, 0, 1), np.clip((cv2.GaussianBlur(sat, (0, 0), 2) - 0.12) / 0.1, 0, 1))
        # decided per window, then smoothed wide: a pixel-by-pixel decision made a patchwork
        # of pulled and unpulled spots inside one view (blotchy, "watercolor" windows)
        if _ADOBE_ISVIEWWIDE:
            isview = cv2.GaussianBlur(isview.astype(np.float32), (0, 0), kk * 1.5)
            isview = np.clip(isview * 1.6, 0, 1)
        else:
            isview = np.clip(_gf(L, isview.astype(np.float32), max(3, work // 250), 0.02), 0, 1)
        m = m * isview
        Lo = Lo - d * m
        # the brightest part of each view (white sky over the trees) gets its own extra pull,
        # so the sky shows blue instead of white
        if _ADOBE_VIEWHL > 0:
            Lo = Lo - _ADOBE_VIEWHL * m * np.clip(Lo - (target + 0.4), 0, None)
        vm = m
        _tone_adobe.vm = vm
        if nbulb:
            _wlog(f'merge: {nbulb} light bulbs left bright (not windows)')
        if nsun:
            _wlog(f'merge: {nsun} sunlight patches on walls/glass left bright (not windows)')
        if n_ > 1:
            _wlog(f'merge: {n_ - 1} window views brought down (up to {float(d.max()):.1f} stops)')
    except Exception as e:
        _wlog(f'merge: window pull skipped: {e}')
    g = cv2.resize((Lo - L0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = lin * (k * np.exp2(g))[..., None]
    del g
    out = out / (1 + np.maximum(out - 0.8, 0) * 0.6)
    if vm is not None and _ADOBE_VIEWSAT > 0:
        # a little colour and clarity in the views (blue sky, green trees), like Raj's touch-up
        # core of the view only: the boost spread onto the white window frames turned them cyan
        vme = cv2.erode(vm.astype(np.float32), np.ones((5, 5), np.uint8))
        vmf = cv2.resize(cv2.GaussianBlur(vme, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        Yo = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = np.maximum(Yo + (out - Yo) * (1 + _ADOBE_VIEWSAT * vmf), 0)
        del vmf, Yo
    _wlog(f'merge: Photoshop-style tone (highlights {_ADOBE_HL}, shadows {_ADOBE_SH})')
    return np.clip(_srgb_gamma(np.clip(out, 0, 1)), 0, 1).astype(np.float32)


def _rf_spread(src, guide, sigma_s, sigma_r, iters=3):
    """Edge-aware spread (domain-transform recursive filter): values travel along smooth
    shading and stop at edges in the guide."""
    J = src.astype(np.float64).copy()
    gx = np.abs(np.diff(guide.astype(np.float64), axis=1))
    gy = np.abs(np.diff(guide.astype(np.float64), axis=0))
    dx = 1 + sigma_s / sigma_r * gx
    dy = 1 + sigma_s / sigma_r * gy
    for i in range(iters):
        sh = sigma_s * np.sqrt(3) * 2 ** (iters - i - 1) / np.sqrt(4 ** iters - 1)
        a = np.exp(-np.sqrt(2) / sh)
        Vx = a ** dx
        Vy = a ** dy
        for c in range(1, J.shape[1]):
            J[:, c] += Vx[:, c - 1] * (J[:, c - 1] - J[:, c])
        for c in range(J.shape[1] - 2, -1, -1):
            J[:, c] += Vx[:, c] * (J[:, c + 1] - J[:, c])
        for r in range(1, J.shape[0]):
            J[r] += Vy[r - 1] * (J[r - 1] - J[r])
        for r in range(J.shape[0] - 2, -1, -1):
            J[r] += Vy[r] * (J[r + 1] - J[r])
    return J.astype(np.float32)


def _white_lift(img, k, strip=512):
    """White surfaces in shade (a tub's side, a shower base, trim away from the window) come out
    grey after the merge; editors brush them back to white. Neutral, already fairly light areas
    are lifted towards white by their smooth base, so texture and edges stay as they are."""
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    r = max(4, img.shape[1] // 400)
    sm = cv2.resize(L, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    base = cv2.resize(_gf(sm / 100.0, sm / 100.0, max(2, r // 4), 0.004) * 100.0, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
    C = np.hypot(lab[..., 1], lab[..., 2])
    Cs = cv2.GaussianBlur(C, (0, 0), r)
    wc = np.clip((10 - Cs) / 5, 0, 1)
    wl = np.clip((base - 40) / 15, 0, 1) * np.clip((93 - base) / 8, 0, 1)
    # deep shade on a white object (the side of a tub, the base of a shower): reached from the
    # object's lit white part through smooth shading only. The spread stops at real edges, so a
    # dark floor or cabinet next to it is never lifted
    try:
        ss = 640.0 / L.shape[1]
        Ls = cv2.resize(L, None, fx=ss, fy=ss, interpolation=cv2.INTER_AREA)
        Cl = cv2.resize(Cs, (Ls.shape[1], Ls.shape[0]), interpolation=cv2.INTER_AREA)
        seed = ((Ls > 80) & (Cl < 8)).astype(np.float32)
        reach = np.clip(_rf_spread(seed, cv2.GaussianBlur(Ls, (0, 0), 1.5), 120.0, 12.0) * 2.5, 0, 1)
        # smooth, so a reflective surface (a steel fridge) doesn't get a patchy lift
        if _ADOBE_WLGATE:
            reach = cv2.GaussianBlur(reach, (0, 0), 6)
        reach = cv2.resize(reach, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
        # only shade that belongs to a white object is lifted; grey carpet, steel and concrete
        # keep their tone (lifting every neutral surface washed offices out)
        if _ADOBE_WLGATE:
            deep = np.clip((base - 26) / 12, 0, 1) * reach
            wl = wl * reach
        else:
            deep = np.clip((base - 26) / 12, 0, 1) * (0.45 + 0.55 * reach)
    except Exception as e:
        deep = None
        if _ADOBE_WLGATE:
            wl = wl * 0
        _wlog(f'merge: deep white lift skipped: {e}')
    add = k * np.clip(91 - base, 0, None) * wc * wl
    if deep is not None:
        add = np.maximum(add, min(1.0, k * 1.25) * np.clip(89 - base, 0, None) * wc * deep)
    lab[..., 0] = np.clip(L + add, 0, 100)
    # a lifted white keeps its tint small (grey shade often carries a blue cast)
    f = 1 - 0.5 * np.clip(add / 10, 0, 1)
    lab[..., 1] *= f
    lab[..., 2] *= f
    _wlog(f'merge: whites in shade lifted ({100 * float((add > 3).mean()):.0f}% of the photo)')
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)


def _ext_shadows(img, stops):
    """Exterior: walls and plants in shade lifted like Lightroom's Shadows slider (smooth,
    edge-aware base, so no halos at the roof line); the sky and sunny areas are untouched."""
    h, w = img.shape[:2]
    sw = 1200; sh = int(sw * h / w)
    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    Ls = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)[..., 0] / 100.0
    base = _gf(Ls, Ls, 12, 0.003)
    wgt = np.clip((0.58 - base) / 0.22, 0, 1) * np.clip((base - 0.05) / 0.08, 0, 1)
    g = cv2.resize(np.exp2(stops * wgt).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lin = _srgb_lin(np.clip(img, 0, 1)) * g[..., None]
    lin = lin / (1 + np.maximum(lin - 0.85, 0) * 0.8)
    _wlog(f'exterior: shaded areas lifted (up to {stops:.1f} stops on {100 * float((wgt > 0.5).mean()):.0f}% of the photo)')
    return np.clip(_srgb_gamma(np.clip(lin, 0, 1)), 0, 1).astype(np.float32)


_ACR = os.environ.get('HSH_MERGE_ACR', '0') == '1'   # Photoshop/Lightroom way: one merge + global Camera Raw sliders, no masks
_NATURAL_ADJ = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get(
    'HSH_NATURAL_ADJ', 'contrast=45,highlights=-24,shadows=-29,whites=1').split(',') if kv)}
_ACR_VIEWDEF = float(os.environ.get('HSH_ACR_VIEWDEF', '0'))   # extra definition in views
_ACR_VIEWDARK = float(os.environ.get('HSH_ACR_VIEWDARK', '0'))   # stops darker in views
_ACR_VIEWDESAT = float(os.environ.get('HSH_ACR_VIEWDESAT', '0'))   # views: less cyan, natural blue
_NATURAL_WIN = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get(
    'HSH_NATURAL_WIN', 'contrast=20,clarity=35,vibrance=-25').split(',') if kv)}
_NATURAL_WINGATE = float(os.environ.get('HSH_NATURAL_WINGATE', '0.2'))   # stops above the room's light walls where the window finish starts
_NATURAL_WINHI_CLEAR = float(os.environ.get('HSH_NATURAL_WINHI_CLEAR', '0.7'))
_NATURAL_WINHI = float(os.environ.get('HSH_NATURAL_WINHI', '0.42'))   # linear level of the bright part (sky) of a view
_NATURAL_WINMID = float(os.environ.get('HSH_NATURAL_WINMID', '0.15'))   # linear mid level of a window view (Raj's views ~1 stop under the room)
_ACR_EPS = float(os.environ.get('HSH_ACR_EPS', '0.08'))   # edge-preserving strength of the tone base (smaller = no halos)
_ACR_R = int(os.environ.get('HSH_ACR_R', '60'))
_ACR_HK = float(os.environ.get('HSH_ACR_HK', '1.6'))
_ACR_KNEE = float(os.environ.get('HSH_ACR_KNEE', '0.5'))
_ACR_SET = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get(
    'HSH_ACR', 'shadows=47,highlights=-70,contrast=11,whites=6,blacks=-15,vibrance=10,l75=76').split(','))}


def _tone_acr(lin, st=None):
    """Camera Raw's Basic panel on the 32-bit merge, applied to the whole photo the same way:
    Exposure (auto, light walls to a set level), Highlights/Shadows (an edge-aware base layer,
    so detail and edges stay as they are), Whites/Blacks, Contrast, Vibrance. No masks, no
    per-window treatment: windows are simply the merge's own brighter areas, like in Photoshop."""
    st = dict(_ACR_SET, **(st or {}))
    h, w = lin.shape[:2]
    Y = np.maximum(0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2], 1e-7)
    work = 1200
    ws = (work, int(round(work * h / w)))
    Ys = cv2.resize(Y, ws, interpolation=cv2.INTER_AREA)
    mid = np.log2(0.18)
    k0 = 0.18 / float(np.percentile(Ys, 60))
    Ls = np.log2(Ys * k0)
    # base layer: large, edge-aware (like ACR's highlight/shadow recovery, which keeps edges)
    base = _gf(Ls.astype(np.float32), Ls.astype(np.float32), max(6, work // _ACR_R), _ACR_EPS)
    d = base - mid
    S = st['shadows'] / 100.0
    H = max(0.0, -st['highlights'] / 100.0)   # Highlights -70 = 0.7 of recovery
    lift = S * 1.3 * np.clip(-d / 3.0, 0, 1) ** 0.8 * np.clip(-d, 0, None) / np.maximum(np.clip(-d, 0, None), 1e-3) * np.clip(-d, 0, 1.6)
    # Highlights -: above a knee the bright base (windows, glass doors) is compressed, so a view
    # several stops brighter than the room lands just above the walls with its detail
    comp = -np.clip(d - _ACR_KNEE, 0, None) * (1 - max(0.12, 1 - H * _ACR_HK))
    gain_s = np.exp2(lift + comp).astype(np.float32)
    gain = cv2.resize(gain_s, (w, h), interpolation=cv2.INTER_LINEAR) * k0
    if _ACR_VIEWDEF > 0 or _ACR_VIEWDARK > 0:
        # views (the bright end of the base layer) get more definition and a touch more depth,
        # like Raj's crisp windows. Weighted smoothly by brightness - no masks, no edges
        # a view = brighter than the room's middle AND has colour (sky, trees); a white ceiling
        # near the lights is bright but neutral and stays as it is
        sm_l = cv2.resize(lin, ws, interpolation=cv2.INTER_AREA)
        sat_ = sm_l.std(2) / np.maximum(sm_l.mean(2), 1e-6)
        sat_ = cv2.GaussianBlur(sat_.astype(np.float32), (0, 0), 3)
        wv = (np.clip((d + 0.3) / 1.0, 0, 1) * np.clip((sat_ - 0.07) / 0.10, 0, 1)).astype(np.float32)
        wv = _gf(Ls.astype(np.float32), wv, max(4, work // 150), 0.05)
        wv = cv2.resize(np.clip(wv, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)
        _acr_wv = wv
        del sm_l, sat_
        base_up = cv2.resize(base.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        for y0 in range(0, h, 512):
            Lf = np.log2(Y[y0:y0 + 512] * k0)
            det = Lf - base_up[y0:y0 + 512]
            # mid-scale clarity on top of the fine detail (leaves, fences, rooftops)
            mid_ = Lf - cv2.GaussianBlur(Lf, (0, 0), max(2.0, w / 800.0))
            ww = wv[y0:y0 + 512]
            gain[y0:y0 + 512] *= np.exp2(ww * (_ACR_VIEWDEF * (0.5 * det + mid_) - _ACR_VIEWDARK)).astype(np.float32)
        del base_up
    out = np.empty((h, w, 3), np.float32)
    # exposure so the light walls land at the set level after the rendering below
    def render(x, kx):
        x = x * kx
        sh = 0.55
        over = np.maximum(x - sh, 0)
        x = np.minimum(x, sh) + (1 - sh) * (1 - np.exp(-over / (1 - sh)))
        g = _srgb_gamma(np.clip(x, 0, 1))
        # Blacks / Whites: endpoints; Contrast: gentle S around mid-grey
        b = -st['blacks'] / 100.0 * 0.06
        wt = 1 - st['whites'] / 100.0 * 0.04
        g = np.clip((g - b) / max(wt - b, 1e-3), 0, 1)
        c = st['contrast'] / 100.0
        g = np.clip(g + c * 0.6 * (g - 0.5) * (1 - np.abs(2 * g - 1)), 0, 1)
        return g
    small = cv2.resize(lin, ws, interpolation=cv2.INTER_AREA) * cv2.resize(gain, ws, interpolation=cv2.INTER_AREA)[..., None]
    def l75(kx):
        g = render(small, kx).astype(np.float32)
        return float(np.percentile(cv2.cvtColor(g, cv2.COLOR_RGB2LAB)[..., 0], 75))
    lo, hi = 0.25, 8.0
    for _ in range(18):
        m_ = (lo * hi) ** 0.5
        if l75(m_) < st['l75']:
            lo = m_
        else:
            hi = m_
    kx = (lo * hi) ** 0.5
    for y0 in range(0, h, 512):
        out[y0:y0 + 512] = render(lin[y0:y0 + 512] * gain[y0:y0 + 512, :, None], kx)
    # Vibrance: more colour on the less colourful (protects skin/wood from going orange)
    v = st['vibrance'] / 100.0
    if v:
        for y0 in range(0, h, 512):
            lab = cv2.cvtColor(out[y0:y0 + 512], cv2.COLOR_RGB2LAB)
            C = np.hypot(lab[..., 1], lab[..., 2])
            f = 1 + v * 0.8 * np.clip(1 - C / 40, 0, 1)
            lab[..., 1] *= f
            lab[..., 2] *= f
            out[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    if _ACR_VIEWDESAT > 0 and '_acr_wv' in dir():
        for y0 in range(0, h, 512):
            lab = cv2.cvtColor(out[y0:y0 + 512], cv2.COLOR_RGB2LAB)
            f = 1 - _ACR_VIEWDESAT * _acr_wv[y0:y0 + 512]
            lab[..., 1] *= f
            lab[..., 2] *= f
            out[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    _wlog(f'merge: Camera Raw sliders - exposure {np.log2(kx * k0 / 1.0):+.2f}, shadows {st["shadows"]:.0f}, '
          f'highlights {st["highlights"]:.0f}, contrast {st["contrast"]:.0f}, whites {st["whites"]:.0f}, '
          f'blacks {st["blacks"]:.0f}, vibrance {st["vibrance"]:.0f}')
    return out


def _natural_windows(img, lin_small):
    """Natural look: each window the AI finds gets ONE even finish over the whole glass - a bit
    darker, more contrast and clarity, calmer blue - like an editor's window mask in Photoshop
    (Raj's crisp views). Even per window, so nothing patchy; soft edges snapped to the frame."""
    import adjust as _adj
    sw_ = lin_small.shape[1]; sh_ = lin_small.shape[0]
    small = cv2.resize(img, (sw_, sh_), interpolation=cv2.INTER_AREA)
    lab_ = _scene_labels(small, sw_, sh_)
    if lab_ is None:
        return img
    ai = np.clip((lab_[0] * (1 - lab_[1]) - 0.35) / 0.3, 0, 1).astype(np.float32)
    bin_ = (ai > 0.5).astype(np.uint8)
    cnt_, _h = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill_ = np.zeros_like(bin_)
    cv2.drawContours(fill_, cnt_, -1, 1, -1)
    Ys_ = np.log2(np.maximum(lin_small.mean(2), 1e-6))
    r75_ = float(np.percentile(Ys_, 75))
    ncc_, lcc_ = cv2.connectedComponents(fill_)
    keep = np.zeros(fill_.shape, np.float32)
    for c_ in range(1, ncc_):
        sel_ = lcc_ == c_
        if sel_.mean() < 0.002:
            continue
        rgb_ = lin_small[sel_]
        sat_ = rgb_.std(1) / np.maximum(rgb_.mean(1), 1e-6)
        if float(np.percentile(sat_, 90)) < _ADOBE_SUNSAT:      # no colour: white door/wall
            continue
        if float(np.median(Ys_[sel_])) < r75_ - 0.5:            # darker than the walls: reflection
            continue
        if float(np.median(Ys_[sel_])) < r75_ + 0.3 and float(np.median(sat_)) < 0.10:
            continue        # neutral and only wall-bright: a jamb or frame piece, not a view

        keep[sel_] = 1
    if keep.max() == 0:
        return img
    Lg = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0] / 100.0
    guide_ = cv2.GaussianBlur((Lg * 100).astype(np.float32), (0, 0), 1.5)
    Yl_ = lin_small.mean(2)
    H_, W_ = img.shape[:2]
    # each window on its own: grown to its frame (through screens/curtain mesh, stopped by real
    # edges), with its own exposure - windows never borrow each other's exposure
    logk = np.zeros(keep.shape, np.float32)
    cover = np.zeros(keep.shape, np.float32)
    clear_ = np.zeros(keep.shape, np.float32)
    for c_ in range(1, ncc_):
        core_ = (lcc_ == c_) & (keep > 0)
        if core_.sum() < 20:
            continue
        seed_ = cv2.erode(core_.astype(np.float32), np.ones((5, 5), np.uint8))
        if seed_.sum() < 5:
            seed_ = core_.astype(np.float32)
        reach_ = _rf_spread(seed_, guide_, 80.0, 16.0)
        # only a few pixels past the AI outline: growing further crept onto the bright wall and
        # left a dark halo around small windows
        near_ = cv2.dilate(core_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        reg_ = np.clip(reach_ * 3.0, 0, 1) * near_
        reg_ = np.maximum(reg_, core_.astype(np.float32))
        # exposure from the bright part of the view (sky / sunlit), so the sky stays light like
        # Raj's and trees/buildings get their depth from the merge itself
        ref_ = float(np.percentile(Yl_[core_], 80))
        is_clear = float((Ys_[core_] > r75_ + 0.6).mean()) > 0.6
        # clear windows: a lighter, softer view like Raj's (pale blue sky)
        lk_ = np.log2((_NATURAL_WINHI_CLEAR if is_clear else _NATURAL_WINHI) / max(ref_, 1e-6))
        lk_ = min(lk_, 0.0) if ref_ > 0 else 0.0
        upd = reg_ > cover
        logk[upd] = lk_
        # clear window (most of the glass well brighter than the room) or screened/tinted
        clear_[upd] = 1.0 if is_clear else 0.0
        cover = np.maximum(cover, reg_)
    if cover.max() == 0:
        return img
    # all clear windows of a photo share one exposure: a small separate piece of the same window
    # (its end, behind a frame bar) got its own much darker exposure and showed as a dark bar
    if clear_.max() > 0:
        cl_px = (clear_ > 0.5) & (cover > 0.5)
        logk[cl_px] = float(np.median(logk[cl_px]))
    cover = cv2.erode(cover, np.ones((3, 3), np.uint8))
    m = _gf(Lg.astype(np.float32), cv2.GaussianBlur(cover, (0, 0), 1.0), 2, 0.001)
    # within the glass only: a thin band at the edge (white trim, frame) keeps the room's look
    # and the finish fades in over it, so nothing dark spills onto the trim or the wall
    inner_ = cv2.erode((cover > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    gate_ = np.clip(_gf(Lg.astype(np.float32), cv2.GaussianBlur(inner_, (0, 0), 1.5), 2, 0.001), 0, 1)
    gate_ = gate_ * np.clip((cv2.GaussianBlur(Lg.astype(np.float32), (0, 0), 2) - 0.50) / 0.18, 0, 1)
    # clear windows: only what is really brighter than the room (the view) - the white trim and
    # the wall around a small window are not, so they can't turn into a dark halo
    g_bright = np.clip((Ys_ - (r75_ + 0.6)) / 0.5, 0, 1).astype(np.float32)
    g_bright = np.clip(_gf(Lg.astype(np.float32), g_bright, 2, 0.001), 0, 1)
    cl_ = cv2.dilate(clear_, np.ones((15, 15), np.uint8))
    gate_ = gate_ * (1 - cl_) + g_bright * cl_
    m = m * gate_
    m = cv2.resize(np.clip(m, 0, 1), (W_, H_), interpolation=cv2.INTER_LINEAR)[..., None]
    # smooth exposure field (no blocks): spread each window's value a little past its edge
    logk_s = cv2.dilate(logk, np.ones((7, 7), np.uint8)) if logk.min() >= 0 else -cv2.dilate(-logk, np.ones((7, 7), np.uint8))
    logk_s = cv2.GaussianBlur(logk_s, (0, 0), 2)
    kv_full = np.exp2(cv2.resize(logk_s, (W_, H_), interpolation=cv2.INTER_LINEAR))[..., None]
    lin_full = getattr(_natural_windows, 'lin', None)
    if lin_full is None:
        return img
    fin = img.copy()
    for y0 in range(0, H_, 512):
        x = lin_full[y0:y0 + 512] * kv_full[y0:y0 + 512]
        over = np.maximum(x - 0.6, 0)
        x = np.minimum(x, 0.6) + 0.4 * (1 - np.exp(-over / 0.4))
        fin[y0:y0 + 512] = _srgb_gamma(np.clip(x, 0, 1))
    u8 = (np.clip(fin, 0, 1) * 255 + 0.5).astype(np.uint8)
    fin = _adj.apply(u8, _NATURAL_WIN).astype(np.float32) / 255.0
    del u8
    _wlog(f'merge: windows from the merge at mid {_NATURAL_WINMID} + {_NATURAL_WIN} on {100 * float((keep > 0).mean()):.1f}% of the photo')
    out = img * (1 - m) + fin * m
    # nothing but the view may get darker: frames, trim and wall keep exactly the merge's look
    # (no dark edge or halo, however soft the mask is)
    # (clear windows only: a screened view is about as bright as the room and IS meant to darken)
    # in clear windows the view is the coloured sky/trees; the white window frame inside the glass
    # is neutral and must stay white too (it was turning dark grey with the view's exposure)
    sat_px = lin_small.std(2) / np.maximum(lin_small.mean(2), 1e-6)
    sat_px = cv2.GaussianBlur(sat_px.astype(np.float32), (0, 0), 0.8)
    # brightness of the open sky in the clear windows: neutral things clearly darker than it (white
    # frame, jamb, sash) are window parts, not view - they keep the room's look
    clr_px = (clear_ > 0.5) & (cover > 0.5)
    sky_ref = float(np.percentile(Ys_[clr_px], 80)) if clr_px.any() else r75_ + 3.0
    neutral_ = np.clip((0.12 - sat_px) / 0.05, 0, 1) * np.clip((sky_ref - 0.4 - Ys_) / 0.4, 0, 1)
    # anything clearly darker than the open sky (frame, jamb, sash, even trees) keeps the merge's
    # look: only the sky itself is brought down
    dark_ = np.clip((sky_ref - 0.5 - Ys_) / 0.4, 0, 1)
    prot = cv2.dilate(np.maximum(dark_, neutral_).astype(np.float32), np.ones((3, 3), np.uint8))   # cover the fringe on the frame edge
    prot = (prot * cv2.dilate(clear_, np.ones((15, 15), np.uint8))).astype(np.float32)
    prot = cv2.resize(cv2.GaussianBlur(prot, (0, 0), 1.0), (W_, H_), interpolation=cv2.INTER_LINEAR)[..., None]
    out = np.where(out < img, img * prot + out * (1 - prot), out)
    if os.environ.get('HSH_WINDUMP'):
        np.savez('/tmp/windump.npz', Ys=Ys_, r75=r75_, sat=sat_px, prot=cv2.resize(prot[..., 0], (Ys_.shape[1], Ys_.shape[0])),
                 m=cv2.resize(m[..., 0], (Ys_.shape[1], Ys_.shape[0])), clear=clear_, cover=cover, logk=logk)
    return out


def _process_interior_acr(frames, items):
    frames = sorted(frames, key=lambda f: -float(f.mean()))
    lin = _merge_ext(frames)
    img = _tone_acr(lin)
    lin_small = cv2.resize(lin, (1500, int(round(1500 * lin.shape[0] / lin.shape[1]))), interpolation=cv2.INTER_AREA)
    _natural_windows.lin = lin
    if _NATURAL_WIN:
        try:
            img = _natural_windows(img, lin_small)
        except Exception as e:
            _wlog(f'merge: window finish skipped: {e}')
    del lin_small
    _natural_windows.lin = None
    del lin
    if _NATURAL_ADJ:
        # the house standard: Vanessa's QC adjustment on 764 E LA (same maths as the Adjust panel)
        import adjust as _adj
        u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        img = _adj.apply(u8, _NATURAL_ADJ).astype(np.float32) / 255.0
        del u8
        _wlog(f'merge: house standard adjustment {_NATURAL_ADJ}')
    lp = _lens_params(items[0].get('model', ''), items[0].get('focal'), items[0])
    if lp:
        img = _lens(img, *lp)
    room_s = cv2.resize(img, (1500, int(round(1500 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    img = _sharpen(img, amt=0.35, lc=0.0)
    img, Mw = _verticals(img, lines_from=room_s)

    def geometry(other):
        o = _lens(other, *lp) if lp else other
        if Mw is not None:
            o = cv2.warpPerspective(o, Mw, (o.shape[1], o.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return o
    return img, geometry


def _process_interior(frames, items):
    if (_ACR or OPTIONS.get('look') == 'natural') and len(frames) > 1 and not any(it.get('synthetic') for it in items):
        return _process_interior_acr(frames, items)
    frames = sorted(frames, key=lambda f: -float(f.mean()))
    adobe = _ADOBE and len(frames) > 1 and not any(it.get('synthetic') for it in items)
    lin = _merge_ext(frames)
    hl_detail = None if adobe else _radiance_detail(lin)
    rad = cv2.resize(lin, (1500, int(1500 * lin.shape[0] / lin.shape[1])), interpolation=cv2.INTER_AREA).mean(2)
    img = _tone_adobe(lin) if adobe else _tone_int(lin).astype(np.float32)
    view_keep = None
    _adobe_ai_view = None
    _adobe_simple = None
    if adobe and getattr(_tone_adobe, 'vm', None) is not None:
        # the views as the merge made them (deep blue sky, coloured trees): the room steps that
        # follow (brightening, neutral whites, final whites) wash them out, so they come back at the end
        vk_m = cv2.resize(_tone_adobe.vm, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        # full-resolution gate: only pixels that are really bright in the merge (the view), so
        # nothing of the darker pre-finish wall comes back around the window
        Yl = np.log2(np.maximum(lin.mean(2), 1e-6))
        room_f = float(np.percentile(Yl[::7, ::7], 75))
        gate = np.clip((Yl - room_f - 0.9) / 0.5, 0, 1).astype(np.float32)
        gate = cv2.GaussianBlur(cv2.morphologyEx(gate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (0, 0), 1.2)
        vk_m = np.minimum(vk_m, gate)
        del Yl, gate
        view_keep = (img.copy(), vk_m)
    if adobe and _ADOBE_AIVIEW:
        # windows the brightness rule can't see (sun screens, tinted glass: the view is about as
        # bright as the room). The AI labels the whole window, so all of it keeps the merged look
        # instead of a patchwork of kept and brightened areas (the "watercolor" windows)
        try:
            sw_ = 1500; sh_ = int(round(sw_ * img.shape[0] / img.shape[1]))
            lab_ = _scene_labels(cv2.resize(img, (sw_, sh_), interpolation=cv2.INTER_AREA), sw_, sh_)
            if lab_ is not None:
                ai_ = np.clip((lab_[0] * (1 - lab_[1]) - 0.35) / 0.3, 0, 1).astype(np.float32)
                # keep only AI windows that are lit like a view (as bright as the room's light
                # walls or brighter). A steel fridge or a glass partition reflecting the room is
                # labelled too, but is darker: kept as merged it became a dark blob
                lsm_ = cv2.resize(lin, (sw_, sh_), interpolation=cv2.INTER_AREA)
                Ys_ = np.log2(np.maximum(lsm_.mean(2), 1e-6))
                r75_ = float(np.percentile(Ys_, 75))
                # a window's inside is all window: trees seen through it are often labelled
                # 'plant' (an indoor class) and left a hole that got the room's brightening
                bin_ = (ai_ > 0.5).astype(np.uint8)
                cnt_, _h = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                fill_ = np.zeros_like(bin_)
                cv2.drawContours(fill_, cnt_, -1, 1, -1)
                ai_ = np.maximum(ai_, cv2.GaussianBlur(fill_.astype(np.float32), (0, 0), 1.5) * (fill_ > 0))
                detm_ = np.abs(cv2.Laplacian(cv2.GaussianBlur(Ys_.astype(np.float32), (0, 0), 0.8), cv2.CV_32F, ksize=3))
                ncc_, lcc_ = cv2.connectedComponents(fill_)
                keep_ = np.zeros_like(ai_)
                simple_ = np.zeros_like(ai_)
                for c_ in range(1, ncc_):
                    sel_ = lcc_ == c_
                    if sel_.mean() < 0.002 or float(np.median(Ys_[sel_])) < r75_ - 0.3:
                        continue
                    dt_ = float(np.mean(detm_[sel_]))
                    # a real view has some colour (sky, trees); a white door or wall the AI
                    # mistook for a window has none
                    rgb_ = lsm_[sel_]
                    sat_ = rgb_.std(1) / np.maximum(rgb_.mean(1), 1e-6)
                    if float(np.percentile(sat_, 90)) < _ADOBE_SUNSAT:
                        continue
                    if os.environ.get('HSH_VIEWDIAG'):
                        _ys2, _xs2 = np.nonzero(sel_)
                        print('AIWIN', c_, 'area%%=%.2f' % (100 * sel_.mean()), 'det=%.3f' % dt_, 'Ymed-r75=%.2f' % (float(np.median(Ys_[sel_])) - r75_), 'bbox', _xs2.min(), _ys2.min(), _xs2.max(), _ys2.max())
                    dy_ = float(np.median(Ys_[sel_])) - r75_
                    if _ADOBE_SCREENSTOPS <= dy_ < 1.2 and dt_ < 0.5:
                        # smooth and a little brighter than the walls: frosted glass or a sheer
                        # blind, not a view; it keeps the room's look (bright, like Raj's)
                        continue
                    keep_[sel_] = 1
                    # screened / tinted windows (not much brighter than the room): the whole
                    # window gets one clean exposure straight from the merge, like an editor masking
                    # in the dark frame. Local tone steps made them blotchy ("watercolor")
                    if float(np.median(Ys_[sel_])) < r75_ + _ADOBE_SCREENSTOPS:
                        simple_[sel_] = 1
                keep_ = cv2.GaussianBlur(cv2.dilate(keep_, np.ones((9, 9), np.uint8)), (0, 0), 3)
                ai_ = ai_ * np.clip(keep_ * 1.5, 0, 1)
                simple_ = cv2.GaussianBlur(cv2.dilate(simple_, np.ones((9, 9), np.uint8)), (0, 0), 3)
                sm_ai = ai_ * np.clip(simple_ * 1.5, 0, 1)
                if float((sm_ai > 0.5).mean()) > 0.002:
                    Yv = cv2.resize(lin, (sw_, sh_), interpolation=cv2.INTER_AREA).mean(2)
                    kv = _ADOBE_SCREENMID / max(float(np.median(Yv[sm_ai > 0.5])), 1e-6)
                    lv = np.clip(lin * kv, 0, None)
                    lv = lv / (1 + np.maximum(lv - 0.7, 0))          # soft roll-off of the brightest sky
                    simple_img = np.clip(_srgb_gamma(np.clip(lv, 0, 1)), 0, 1).astype(np.float32)
                    simple_img = np.clip((simple_img - 0.5) * 1.12 + 0.5, 0, 1)
                    sm_full = cv2.resize(sm_ai, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
                    _adobe_simple = (simple_img, sm_full)
                    _wlog(f'merge: screened windows on {100 * float((sm_ai > 0.5).mean()):.1f}% of the photo -> one clean exposure from the merge')
                ai_ = cv2.resize(ai_, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
                if float((ai_ > 0.5).mean()) > 0.003:
                    vk0 = view_keep[1] if view_keep is not None else np.zeros(img.shape[:2], np.float32)
                    v_im = img.copy()
                    if _adobe_simple is not None:
                        v_im = v_im * (1 - _adobe_simple[1]) + _adobe_simple[0] * _adobe_simple[1]
                    view_keep = (v_im, np.maximum(vk0, ai_))
                    _adobe_ai_view = ai_
                    _wlog(f'merge: AI found windows on {100 * float((ai_ > 0.5).mean()):.1f}% of the photo (kept as merged)')
        except Exception as e:
            _wlog(f'merge: AI window check skipped: {e}')
    try:
        lmask = _light_mask(rad, img.shape)
    except Exception:
        lmask = None
    wmask = None
    wopen = None
    # room-only reference (before window recovery): global interior steps take their statistics
    # from it, so recovering the windows never changes the exposure, colour or straightening of
    # the rest of the room
    room_s = cv2.resize(img, (1500, int(round(1500 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    if len(frames) > 1 and not adobe:
        try:
            img = (_window_blend if WINDOW_MODE == 'blend' else _window_pull)(img, frames, rad, lin)
            wmask = getattr(_window_pull, 'mask', None)
            wopen = getattr(_window_pull, 'sky', None)
        except Exception as e:
            _wlog(f'window pull failed: {e}')
    if adobe:
        # window views: much brighter than the room in the real light. Used only to keep the room
        # steps (brightening curve, neutral whites) off the views, never to cut or paste pixels
        try:
            r_ = np.log2(np.maximum(rad, 1e-6))
            room_ = float(np.percentile(r_, 75))
            m_ = np.clip((r_ - room_ - 1.2) / 1.0, 0, 1).astype(np.float32)
            kk_ = max(7, rad.shape[1] // 40) | 1
            m_ = np.maximum(m_, cv2.morphologyEx(m_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk_, kk_))))
            g_ = cv2.resize(img, (rad.shape[1], rad.shape[0]), interpolation=cv2.INTER_AREA).mean(2).astype(np.float32)
            m_ = np.clip(_gf(g_, m_, max(4, rad.shape[1] // 150), 1e-3), 0, 1)
            if lmask is not None:
                lm_s = cv2.resize(lmask.astype(np.float32), (rad.shape[1], rad.shape[0]), interpolation=cv2.INTER_AREA)
                m_ = m_ * (1 - np.clip(lm_s * 2, 0, 1))
            wmask = cv2.resize(m_, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            if view_keep is not None:
                # the views only (the tone step's mask leaves out smooth sun/lens glow on walls,
                # which must get the room's brightening like the rest of the wall, or it stays a
                # dark blob)
                wmask = np.minimum(wmask, view_keep[1])
            if _adobe_ai_view is not None:
                wmask = np.maximum(wmask, _adobe_ai_view)
            _wlog(f'merge: views kept as merged on {100 * float((wmask > 0.5).mean()):.1f}% of the photo')
        except Exception as e:
            _wlog(f'merge: view mask failed: {e}')
    if lmask is not None and wmask is not None:
        lmask = lmask * (1 - np.clip(cv2.dilate(wmask, np.ones((25, 25), np.uint8)) * 2, 0, 1))
    del lin
    lp = _lens_params(items[0].get('model', ''), items[0].get('focal'), items[0])
    if lp:
        img = _lens(img, *lp)
        room_s = _lens(room_s, *lp)
    img = _white_balance(img, target=(1.0, 0.996, 0.99), stats_from=room_s)
    room_s = room_s * _white_balance.last_gain[None, None, :]
    if wmask is not None and WINDOW_MODE == 'blend' and not adobe:
        img = _view_wb(img, _lens(np.repeat(wmask[..., None], 3, 2), *lp)[..., 0] if lp else wmask)
    if adobe:
        # no stretch curve: on the flat merge it multiplied grout, smudges and wood grain into
        # grit. Brightness is set at the end with one smooth curve to Raj's levels instead
        pass
    else:
        img = _curve_to(img, _INT_Q, _INT_TARGET, 0.75, chroma=_INT_CHROMA, stats_from=room_s)
    room_s = _curve_to(room_s, _INT_Q, _INT_TARGET, 0.75, chroma=_INT_CHROMA)
    # window views keep their colour: blue sky and green trees must not be neutralised
    if wmask is not None:
        wm = _lens(np.repeat(wmask[..., None], 3, 2), *lp)[..., 0] if lp else wmask
        wm = np.clip(wm, 0, 1)[..., None]
        img = _neutral_highlights(img) * (1 - wm) + img * wm
    else:
        img = _neutral_highlights(img)
    room_s = _neutral_highlights(room_s)
    try:
        img = _remove_dust(img)
    except Exception:
        pass
    img = _white_balance(img, target=(1.0, 0.997, 0.992), stats_from=room_s)
    room_s = room_s * _white_balance.last_gain[None, None, :]
    img = _clean(img)
    img = _sharpen(img, amt=_ADOBE_SHARP, lc=0.0) if adobe else _sharpen(img, lc=0.06)
    img, Mw = _verticals(img, lines_from=room_s)
    del room_s

    def geometry(other):
        o = _lens(other, *lp) if lp else other
        if Mw is not None:
            o = cv2.warpPerspective(o, Mw, (o.shape[1], o.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return o
    try:
        img = _apply_highlight_detail(img, geometry, hl_detail)
    except Exception:
        pass
    try:
        # the merge already carries the detail: no extra clarity on top (it made tiles, grout
        # and wood look gritty), only vibrance and warmth
        img = _pop(img, clarity=0.0 if adobe else _INT_POP[0], vib=_INT_POP[1], warm=_INT_POP[2])
    except Exception:
        pass
    img = _contrast_vibrance(img, _FIN_INT * (_ADOBE_FINK if adobe else 1.0))
    if lmask is not None:
        try:
            mg = geometry(np.repeat(lmask[..., None], 3, 2).astype(np.float32))[..., 0]
            img = _clean_lights(img, np.clip(mg, 0, 1))
        except Exception:
            pass
    if adobe and _ADOBE_FINAL:
        # final brightness and softness like Raj's finals: bright, clean whites, gentle contrast
        try:
            sm_ = cv2.cvtColor(cv2.resize(np.clip(img, 0, 1), (900, int(900 * img.shape[0] / img.shape[1])),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0]
            q_ = np.percentile(sm_, [5, 25, 50, 75, 99.5])
            t_ = _ADOBE_FINAL
            xs = [0] + [float(v) for v in q_[:4]] + [max(float(q_[4]), float(q_[3]) + 1), 100]
            ys = [0] + [float(min(max(t, v - 32), v + 32)) for t, v in zip(t_, q_[:4])] + [max(98.0, t_[3] + 1), 100]
            ok = all(b_ > a_ for a_, b_ in zip(xs, xs[1:])) and all(b_ >= a_ for a_, b_ in zip(ys, ys[1:]))
            if ok and _ADOBE_EXPO:
                # like raising Exposure in Lightroom: the light walls/ceiling go to Raj's level and
                # dark things (carpet, black desks) stay dark - real blacks and contrast. A curve
                # pulling every percentile to fixed targets lifted dark carpet into flat grey
                def _l2y(l_):
                    l_ = (l_ + 16) / 116.0
                    return l_ ** 3 if l_ > 6 / 29 else 3 * (6 / 29) ** 2 * (l_ - 4 / 29)
                kx_ = float(np.clip(_l2y(_ADOBE_EXPO75) / max(_l2y(float(q_[3])), 1e-4), 1.0, 4.0))
                out_ = np.empty_like(img)
                sh_ = _ADOBE_SHOULDER
                for y0 in range(0, img.shape[0], 512):
                    li = _srgb_lin(np.clip(img[y0:y0 + 512], 0, 1)) * kx_
                    over = np.maximum(li - sh_, 0)
                    li = np.minimum(li, sh_) + (1 - sh_) * (1 - np.exp(-over / (1 - sh_)))
                    out_[y0:y0 + 512] = np.clip(_srgb_gamma(np.clip(li, 0, 1)), 0, 1)
                img = out_
                ys = [0, 0] + [float(v) for v in np.percentile(cv2.cvtColor(cv2.resize(np.clip(img, 0, 1), (900, int(900 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0], [25, 50, 75])]
                _wlog(f'merge: exposure +{np.log2(kx_):.2f} stops (light walls to L*{_ADOBE_EXPO75:.0f})')
            elif ok:
                img = _l_curve(img, xs, ys)
            if ok:
                # wood, fabrics and plants a bit richer like Raj's (white walls are left alone:
                # only colours that are already clearly coloured get more)
                if _ADOBE_RICH > 0 or _ADOBE_CHROMA != 1:
                    out_ = np.empty_like(img)
                    for y0 in range(0, img.shape[0], 512):
                        lab = cv2.cvtColor(np.clip(img[y0:y0 + 512], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
                        C = np.hypot(lab[..., 1], lab[..., 2])
                        kx = (1 + _ADOBE_RICH * np.clip((C - 6) / 8, 0, 1) * np.clip((lab[..., 0] - 15) / 20, 0, 1)) * _ADOBE_CHROMA
                        lab[..., 1] *= kx
                        lab[..., 2] *= kx
                        out_[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
                    img = out_
                if _ADOBE_WHITELIFT > 0:
                    img = _white_lift(img, _ADOBE_WHITELIFT)
                _wlog(f'merge: final brightness L* {q_[1]:.0f}/{q_[2]:.0f}/{q_[3]:.0f} -> {ys[2]:.0f}/{ys[3]:.0f}/{ys[4]:.0f}')
        except Exception as e:
            _wlog(f'merge: final brightness skipped: {e}')
    if not adobe:
        try:
            img = _window_sky_fill(img, geometry)
        except Exception as e:
            _wlog(f'window sky fill failed: {e}')
        if wopen is not None and not getattr(_window_sky_fill, 'tint', False):
            try:
                img = _window_sky(img, np.clip(geometry(np.repeat(wopen[..., None], 3, 2))[..., 0], 0, 1))
            except Exception as e:
                _wlog(f'window sky failed: {e}')
    elif view_keep is not None:
        try:
            v_img, v_m = view_keep
            vg = np.clip(geometry(v_img), 0, 1)
            mg = np.clip(geometry(np.repeat(v_m[..., None], 3, 2))[..., :1], 0, 1) * _ADOBE_KEEP
            # a little contrast and colour on the views, like Raj's window touch-up
            vg = np.clip((vg - 0.5) * 1.08 + 0.5, 0, 1)
            if _ADOBE_VIEWCRISP > 0:
                # crisp views like Raj's: local contrast on leaves, fences and rooftops
                sg = max(1.5, vg.shape[1] / 1500.0)
                vg = np.clip(vg + _ADOBE_VIEWCRISP * (vg - cv2.GaussianBlur(vg, (0, 0), sg)), 0, 1)
            img = img * (1 - mg) + vg * mg
            del vg
            # cyan glow on white window frames (sky light through the glass, pushed by the merge):
            # frames next to the views go back to white; the blue sky itself is a different blue
            try:
                kd = max(5, img.shape[1] // 60) | 1
                near = cv2.GaussianBlur(cv2.dilate((mg[..., 0] > 0.1).astype(np.float32), np.ones((kd, kd), np.uint8)), (0, 0), kd / 4)
                out_ = np.empty_like(img)
                for y0 in range(0, img.shape[0], 512):
                    lab = cv2.cvtColor(np.clip(img[y0:y0 + 512], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
                    cy = np.clip((-lab[..., 1] - 6) / 6, 0, 1) * np.clip((-lab[..., 2] - 4) / 6, 0, 1) * np.clip((lab[..., 0] - 45) / 15, 0, 1)
                    f = 1 - 0.85 * cy * near[y0:y0 + 512]
                    lab[..., 1] *= f
                    lab[..., 2] *= f
                    out_[y0:y0 + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
                img = out_
            except Exception as e:
                _wlog(f'merge: frame defringe skipped: {e}')
            del mg, view_keep
            _wlog('merge: window views kept as merged (blue sky, coloured views)')
        except Exception as e:
            _wlog(f'merge: keeping views failed: {e}')
    return img, geometry


def _single_raw_frames(frames, items, sl, clipped=None):
    """One RAW, no brackets: make two darker 'brackets' from the RAW itself so the window step
    can use the highlight detail the sensor kept. Pixels the sensor clipped stay white in all of
    them (marked blown), so they never turn into flat grey; the sky fill handles those."""
    if clipped is None:  # fallback: each channel clips at its own level after white balance
        cmax = sl.reshape(-1, 3).max(0)
        clipped = (sl >= cmax[None, None, :] * 0.985).any(2)
    # grow the clipped areas a little: their edges are partly clipped and tinted
    clipped = cv2.dilate(clipped.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    e0 = items[0].get('exposure') or 1.0
    out_f, out_i = list(frames), list(items)
    for f in (2.5, 6.5):
        x = np.clip(_srgb_gamma(np.clip(sl / f, 0, 1)), 0, 1).astype(np.float32)
        x[clipped] = 1.0
        out_f.append(x)
        out_i.append(dict(items[0], exposure=e0 / f, synthetic=True))
    _window_blend.noclip = cv2.GaussianBlur(clipped.astype(np.float32), (0, 0), 1.5)
    print(f'[single] one RAW: made 2 darker versions from it; sensor-clipped {100 * float(clipped.mean()):.1f}% of the photo')
    return out_f, out_i


_SKYFILL = os.environ.get('HSH_WIN_SKYFILL', '1') != '0'


def _window_sky_fill(img, geometry):
    """Window skies that are still pure white (no detail anywhere, e.g. one-shot photos) get a
    natural sky, like the editor does. Only where the AI says 'sky' and the pixels are white and
    flat; trees, buildings and frames in the view are kept."""
    h, w = img.shape[:2]
    geo_lab = geometry                        # labels come from before the lens/level fix...
    if getattr(_window_sky_fill, 'one_shot', False) and getattr(_scene_labels, 'sky', None) is None:
        swl = 1500; shl = int(round(swl * h / w))
        _scene_labels(img, swl, shl)          # labels of the finished photo: no geometry needed
        geo_lab = lambda o: o
    sky_p = getattr(_scene_labels, 'sky', None)
    if not _SKYFILL or sky_p is None:
        return img
    sw = sky_p.shape[1]; sh = sky_p.shape[0]
    sp = geo_lab(np.repeat(cv2.resize(sky_p, (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 3, 2))[..., 0]
    sp = cv2.resize(sp, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    mn = sm.min(2)
    flat = cv2.blur(np.abs(mn - cv2.blur(mn, (5, 5))), (9, 9))
    so = getattr(_scene_labels, 'sky_only', None)
    if so is not None:
        so = geo_lab(np.repeat(cv2.resize(so, (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 3, 2))[..., 0]
        so = cv2.resize(so, (sw, sh), interpolation=cv2.INTER_AREA)
    # white + flat + labelled sky. Bracketed photos: strict 'sky' label (a sunlit white building
    # outside is 'outside' but not sky; real views were recovered from the darker brackets).
    # One-shot photos: any outside view, since there the white is known to carry no data.
    if getattr(_window_sky_fill, 'tint', False):
        return _window_sky_tint(img, geometry, sp, sm, sw, sh)
    one_shot = getattr(_window_blend, 'noclip', None) is not None
    lab_p = sp if (one_shot or so is None) else so
    cand = (lab_p > 0.5) & (mn > 0.88) & (flat < 0.012)
    # one-shot photos: pixels the camera recorded as pure white are known exactly (no data there,
    # whatever grey they came out after toning)
    nc = getattr(_window_blend, 'noclip', None)
    ncf = None
    if nc is not None:
        ncf = geometry(np.repeat(cv2.resize(nc, (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 3, 2))[..., 0]
        nc_s = cv2.resize(ncf, (sw, sh), interpolation=cv2.INTER_AREA)
        # camera-white areas count as sky only ABOVE the view: per column, above the first real
        # view content (trees, cars, buildings - mid-tones, not the dark window bars). The white
        # ground/pavement below the view is never filled with sky.
        clip_s = nc_s > 0.6
        view = sp > 0.5
        content = view & ~clip_s & (mn > 0.12) & (sm.max(2) < 0.85)
        # thin things (door/window frames, rails, letters on the glass) are not 'view': keep only
        # solid areas of real content (a band of trees, cars, buildings)
        kk = max(5, sw // 120) | 1
        content = cv2.morphologyEx(content.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8)) > 0
        has = content.any(0)
        first = np.where(has, content.argmax(0), -1)
        rows = np.arange(sh)[:, None]
        above = (rows < first[None, :]) & has[None, :]
        cand = cand | (clip_s & view & above)
    if one_shot:
        # one-shot photos: replace the window's whole sky like the editor does (pale or white
        # sky that is bright, smooth and sky-coloured), not only the pure-white part
        # pale sky is still a little blue (blue above red); grey/white metal or roofs are not
        bluish = sm[..., 2] >= sm[..., 0] + 0.03
        pale = (sp > 0.5) & (mn > 0.45) & (flat < 0.02) & bluish
        core = cand | pale
        if ncf is not None and getattr(_window_sky_fill, 'synth', False):
            # darker versions of the RAW were blended into the windows: their sky can come out
            # flat grey-teal, and the AI is less sure of it. Smooth sky-coloured view is sky.
            # (camera-white dots left in it are smoothed away before judging it)
            smd = cv2.medianBlur((np.clip(sm, 0, 1) * 255).astype(np.uint8), 5).astype(np.float32) / 255
            mnd = smd.min(2)
            fld = cv2.blur(np.abs(mnd - cv2.blur(mnd, (5, 5))), (9, 9))
            bld = smd[..., 2] >= smd[..., 0] + 0.03
            core = core | ((sp > 0.25) & bld & (fld < 0.02) & (mnd > 0.3))
        if so is not None:
            # sky the AI is sure about and that is smooth and sky-coloured, even if darker or
            # tinted (cyan/teal from the darker versions of the RAW)
            core = core | ((so > 0.6) & bluish & (flat < 0.02) & (mn > 0.2))
        # holes in the AI's window area (a white patch it was unsure about) that are bright and
        # smooth, and enclosed by the window, are sky too
        vw = (sp > 0.5).astype(np.uint8)
        holes = np.zeros((sh, sw), bool)
        nv, lv, sv, _ = cv2.connectedComponentsWithStats(vw)
        for i in range(1, nv):
            x, y, ww_, hh_, ar = sv[i]
            if ar < sw * sh * 0.001:
                continue
            sub = np.pad((lv[y:y + hh_, x:x + ww_] == i).astype(np.uint8), 1)
            ff = sub.copy()
            cv2.floodFill(ff, np.zeros((sub.shape[0] + 2, sub.shape[1] + 2), np.uint8), (0, 0), 1)
            hol = (1 - ff)[1:-1, 1:-1].astype(bool)
            if hol.sum() < 0.4 * ar:          # real holes inside one window, not a whole wall
                holes[y:y + hh_, x:x + ww_] |= hol
        core = core | (holes & (mn > 0.6) & (flat < 0.02) & bluish)
        sp = np.maximum(sp, holes.astype(np.float32))
        if ncf is not None:
            # camera-white pixels inside the window view carry no detail: always part of the sky
            win_s = cv2.dilate((sp > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            core = core | ((nc_s > 0.5) & (sp > 0.2) & win_s)
        # a window view sits inside its frame: white areas running off the side or bottom edge of
        # the photo (an out-of-focus door, a wall edge) are not a view, whatever the AI says
        vv = ((sp > 0.5) | core).astype(np.uint8)
        nv2, lv2 = cv2.connectedComponents(vv)
        edge = np.concatenate([lv2[:, 0], lv2[:, -1], lv2[-1, :]])
        cntb = np.bincount(edge, minlength=nv2)
        bad = np.zeros(nv2, bool); bad[1:] = cntb[1:] > 0.05 * sh
        if os.environ.get('HSH_SKYFILL_DEBUG'):
            print('[skyfill] core %.4f pale %.4f cand %.4f so>0.6 %s bad %d' % (core.mean(), pale.mean(), cand.mean(),
                  None if so is None else round(float((so > 0.6).mean()), 4), int(bad.sum())))
        if os.environ.get('HSH_SKYFILL_DEBUG'):
            for i_ in np.nonzero(bad)[0]:
                ys_, xs_ = np.nonzero(lv2 == i_)
                print('[skyfill] edge comp', i_, 'x %.2f-%.2f y %.2f-%.2f' % (xs_.min() / sw, xs_.max() / sw, ys_.min() / sh, ys_.max() / sh), len(ys_))
        if bad.any():
            badm = bad[lv2]
            core = core & ~badm
            sp = np.where(badm, 0.0, sp).astype(np.float32)
        if os.environ.get('HSH_SKYFILL_DUMP'):
            np.savez(os.environ['HSH_SKYFILL_DUMP'], cand=cand, pale=pale, holes=holes, sp=sp, mn=mn,
                     nc=(nc_s if ncf is not None else np.zeros_like(sp)), sm=sm)
        out_ = _window_sky_replace(img, core, np.maximum(sp, (core > 0).astype(np.float32)), sw, sh)
        if out_ is not None:
            return out_
    cand = cand.astype(np.uint8)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cand)
    keep = np.zeros_like(cand)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > sw * sh * 0.0005:
            keep[lab_ == i] = 1
    if keep.sum() == 0:
        return img
    # reach the pane edges (their last pixels are bright but not perfectly flat), then let the
    # pixels' own brightness decide: near-white rims take the sky, dark frames/mullions don't
    # grow only through bright pixels, so a dark frame stops it (never onto the wall outside)
    bright = (mn > 0.70).astype(np.uint8)
    if ncf is not None:
        bright = bright | (nc_s > 0.3).astype(np.uint8)
    grow = keep.copy()
    for _ in range(8):
        grow = cv2.dilate(grow, np.ones((3, 3), np.uint8)) & bright
    ys, xs = np.nonzero(grow)
    x0, x1 = int(xs.min() * w / sw), min(w, int((xs.max() + 1) * w / sw))
    y0, y1 = int(ys.min() * h / sh), min(h, int((ys.max() + 1) * h / sh))
    soft = cv2.GaussianBlur(grow.astype(np.float32), (0, 0), 1.0)
    a = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
    wgt = np.clip((img[y0:y1, x0:x1].min(2) - 0.70) / 0.15, 0, 1)
    if ncf is not None:
        wgt = np.maximum(wgt, np.clip(ncf[y0:y1, x0:x1], 0, 1))
    a = a * wgt
    sky = _load_sky(max(8, y1 - y0), max(8, x1 - x0), 1)
    # a window shows a slice of sky: a bit lighter near the horizon, like the real thing
    sky = np.clip(sky * 0.96 + 0.04, 0, 1)
    out = img.copy()
    out[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + sky * a[..., None]
    print(f'[window] white window sky filled on {100 * float(keep.mean()):.2f}% of the photo')
    return out


SKY_TINT_LAB = tuple(float(x) for x in os.environ.get('HSH_SKY_TINT', '73,-4,-35').split(','))


def _clean_view(img, geometry, lin, op, sw, sh):
    """Window openings rebuilt from the RAW itself: exposure set so the brightest real detail
    (not the clipped sky) sits just under white, a gentle film-like curve, a little more colour.
    Returned already lens/level corrected (geometry) and composited into img."""
    h, w = img.shape[:2]
    m = op > 0.5
    # an "opening" running off the side of the photo is a bright door edge or wall, not a window
    nb, lb_ = cv2.connectedComponents(m.astype(np.uint8))
    side = np.unique(np.concatenate([lb_[:, 0], lb_[:, -1]]))
    side = side[side > 0]
    if side.size:
        sidem = np.isin(lb_, side)
        m &= ~sidem
        op = op * m
        # the window recovery may have left a grey patch on such a white door edge: even it out
        try:
            sg = geometry(np.repeat(sidem[..., None].astype(np.float32), 3, 2))[..., 0][:h, :w] > 0.5
            # (plus the bright part of the same edge around it)
            Lall = img.mean(2)
            sg = (cv2.dilate(sg.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ((Lall > 0.6) | sg)
            ys_, xs_ = np.nonzero(sg)
            if len(ys_):
                y0_, y1_ = ys_.min(), ys_.max() + 1; x0_, x1_ = xs_.min(), xs_.max() + 1
                cr = img[y0_:y1_, x0_:x1_]; sgc = sg[y0_:y1_, x0_:x1_]
                Lc = cr.mean(2)
                hi = float(np.percentile(Lc[sgc], 90))
                bad = sgc & (Lc < hi - 0.025)
                bad = cv2.dilate(bad.astype(np.uint8), np.ones((15, 15), np.uint8)) & sgc
                if bad.any():
                    f_ = 4
                    small = cv2.resize((np.clip(cr, 0, 1) * 255).astype(np.uint8), None, fx=1 / f_, fy=1 / f_, interpolation=cv2.INTER_AREA)
                    bs = cv2.resize(bad.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
                    fix = cv2.inpaint(small, bs, 7, cv2.INPAINT_TELEA)
                    fix = cv2.resize(fix, (cr.shape[1], cr.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
                    bm = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 3)[..., None]
                    img = img.copy()
                    img[y0_:y1_, x0_:x1_] = cr * (1 - bm) + fix * bm
                    _wlog('window sky tint: grey patch on a white door edge evened out')
        except Exception as e:
            _wlog(f'window sky tint: door edge fix skipped ({e})')
    if m.sum() < 1000:
        raise RuntimeError('no opening')
    mx = lin.max(2)
    top = float(mx[::4, ::4].max())
    vals = mx[m][::7]
    # brightest real detail: just under where the sensor clipped
    real = vals[vals < top * 0.97]
    ref = float(np.percentile(real, 97)) if real.size > 100 else top
    g = float(os.environ.get('HSH_VIEW_EXP', '0.92')) / max(ref, 1e-4)
    v = np.clip(lin * g, 0, None)
    # soft shoulder so near-white stays smooth (no hard clipping edges)
    v = v / (1 + 0.25 * v)
    v = v * 1.25
    v = np.clip(v, 0, 1) ** (1 / 2.2)
    # gentle S-curve and colour
    # open the shadows a little (palm undersides, trunks in shade), then a gentle S-curve
    v = v ** float(os.environ.get('HSH_VIEW_SHADOW', '0.8'))
    # contrast of the view (QC asked for about +5 on the palms over the first version)
    v = np.clip(0.5 + (v - 0.5) * float(os.environ.get('HSH_VIEW_CONTRAST', '1.12')), 0, 1)
    lab = cv2.cvtColor(v.astype(np.float32), cv2.COLOR_RGB2LAB)
    sat = float(os.environ.get('HSH_VIEW_SAT', '1.3'))
    lab[..., 1] *= sat; lab[..., 2] *= sat
    v = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    # a clean, slightly soft window like an editor's (no grain or jaggy leaf edges)
    ys0, xs0 = np.nonzero(m)
    y0c, y1c = max(0, ys0.min() - 20), ys0.max() + 21; x0c, x1c = max(0, xs0.min() - 20), xs0.max() + 21
    vc = v[y0c:y1c, x0c:x1c].astype(np.float32)
    dd = max(5, int(round(w / 1000))) | 1
    vc = cv2.bilateralFilter(vc, dd, 0.06, dd)
    v = v.astype(np.float32); v[y0c:y1c, x0c:x1c] = vc
    vg = geometry(v.astype(np.float32))
    mg = geometry(np.repeat(op[..., None].astype(np.float32), 3, 2))[..., 0]
    vg = vg[:h, :w]; mg = mg[:h, :w]
    # the opening, a hair inside its edge, feathered (the frame stays from the room photo)
    mb = (mg > 0.5).astype(np.uint8)
    # fill every hole inside an opening (palms, trunks, rooftop units the recovery left out):
    # the whole view comes from the RAW, so nothing half-processed shows through
    ff = mb.copy(); hh_, ww_ = ff.shape
    fmask = np.zeros((hh_ + 2, ww_ + 2), np.uint8)
    inv = (1 - ff).astype(np.uint8)
    cv2.floodFill(inv, fmask, (0, 0), 0)          # outside of everything -> 0; holes stay 1
    for (sx, sy) in ((ww_ - 1, 0), (0, hh_ - 1), (ww_ - 1, hh_ - 1)):
        if inv[sy, sx]:
            cv2.floodFill(inv, np.zeros((hh_ + 2, ww_ + 2), np.uint8), (sx, sy), 0)
    mb = np.maximum(mb, inv)
    # windows are straight-sided: fill each opening out to its convex outline (bites taken out
    # of the edge by a palm crown or a unit are window too), but not past the dark frame
    nc_, lc_, stc_, _ = cv2.connectedComponentsWithStats(mb)
    hull = np.zeros_like(mb)
    for k_ in range(1, nc_):
        if stc_[k_, cv2.CC_STAT_AREA] < 2000:
            continue
        cnts, _ = cv2.findContours((lc_ == k_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
    frame_dark = img.mean(2) < 0.18
    mb = np.maximum(mb, hull & ~frame_dark.astype(np.uint8) * 0 + (hull & (~frame_dark).astype(np.uint8)))
    mb = (mb > 0).astype(np.uint8)
    # specks left out inside (dark leaf bits) close up too
    kcl = max(15, w // 300) | 1
    mb = np.maximum(mb, cv2.morphologyEx(mb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kcl, kcl))) & np.maximum(hull, mb))
    mm = cv2.erode(mb, np.ones((5, 5), np.uint8)).astype(np.float32)
    mm = cv2.GaussianBlur(mm, (0, 0), 2.0)[..., None]
    out = img * (1 - mm) + vg * mm
    if os.environ.get('HSH_CLEAN_DUMP'):
        cv2.imwrite(os.environ['HSH_CLEAN_DUMP'], (np.clip(mm[..., 0], 0, 1) * 255).astype(np.uint8))
    _wlog(f'window sky tint: view rebuilt from the RAW (exposure x{g:.2f})')
    smo = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
    return out.astype(np.float32), smo


def _window_sky_tint(img, geometry, sp, sm, sw, sh):
    """Single photos whose window sky the camera clipped: the view (trees, roofs, units) was
    recovered from darker versions of the RAW, but the sky itself has no colour left (comes out
    grey/teal with white specks). Like the editor: give that sky a clean sky-blue colour, no new
    sky and no clouds; everything else in the view keeps its own colour. Leaf edges get a partial
    shift (by how close each pixel is to the old sky colour), so fronds keep their detail."""
    h, w = img.shape[:2]
    _TA = []
    clean = False
    lin_ = getattr(_window_sky_fill, 'lin', None)
    op0 = getattr(_window_pull, 'open', None)
    if lin_ is not None and op0 is not None and os.environ.get('HSH_VIEW_CLEAN', '1') == '1':
        # the view straight from the RAW, simply darkened and toned (like an editor taking the
        # window from a darker exposure): natural palms and roofs, no crunchy recovery edges.
        try:
            img, sm = _clean_view(img, geometry, lin_.astype(np.float32), op0, sw, sh)
            clean = True
        except Exception as e:
            _wlog(f'window sky tint: clean view skipped ({e})')
        _window_sky_fill.lin = None
    lab_s = cv2.cvtColor(np.clip(sm, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    # the old sky: smooth, light, cyan/blue/grey (not green, not warm), in the AI's outside view;
    # judged after a median filter so the white specks don't break it up
    smd = cv2.medianBlur((np.clip(sm, 0, 1) * 255).astype(np.uint8), 5)
    ld = cv2.cvtColor(smd, cv2.COLOR_RGB2LAB).astype(np.float32)
    ld[..., 0] *= 100.0 / 255; ld[..., 1:] -= 128
    Ld = ld[..., 0]
    fl = cv2.blur(np.abs(Ld - cv2.blur(Ld, (5, 5))), (9, 9)) / 100
    nc = getattr(_window_blend, 'noclip', None)
    nc_s = None
    if nc is not None:
        ncf = geometry(np.repeat(cv2.resize(nc, (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 3, 2))[..., 0]
        nc_s = cv2.resize(ncf, (sw, sh), interpolation=cv2.INTER_AREA)
    view = sp > 0.4
    op = getattr(_window_pull, 'open', None)
    if op is not None:
        # only inside the window openings found by the window recovery (never a white door edge
        # or wall the AI calls 'outside')
        try:
            op_g = geometry(np.repeat(op[..., None], 3, 2).astype(np.float32))[..., 0]
            op_s = cv2.resize(op_g, (sw, sh), interpolation=cv2.INTER_AREA)
            # small holes in the opening mask (spots the recovery skipped) are still window
            ob = (op_s > 0.5).astype(np.uint8)
            nH, lH, stH, _ = cv2.connectedComponentsWithStats(1 - ob)
            for k_ in range(1, nH):
                x_, y_, ww_, hh_, ar_ = stH[k_]
                if x_ > 0 and y_ > 0 and x_ + ww_ < sw and y_ + hh_ < sh and ar_ < sw * sh * 0.002:
                    ob[lH == k_] = 1
            op_s = np.maximum(op_s, ob.astype(np.float32))
            # openings running off the side of the photo are a door edge or wall, not a window
            nb2, lb2 = cv2.connectedComponents((op_s > 0.5).astype(np.uint8))
            side2 = np.unique(np.concatenate([lb2[:, 0], lb2[:, -1]]))
            side2 = side2[side2 > 0]
            if side2.size:
                op_s = op_s * ~np.isin(lb2, side2)
            # the openings are reliable: inside them the AI only needs to be mildly sure
            view = (op_s > 0.5) & (sp > 0.15)
            sp = np.maximum(sp, 0.5) * np.clip(op_s * 2 - 0.5, 0, 1)
        except Exception as e:
            _wlog(f'window sky tint: openings not usable ({e})')
    grey = np.hypot(ld[..., 1], ld[..., 2]) < 10
    skyish = view & (Ld > 45) & (fl < 0.02) & (grey | ((ld[..., 2] < 2) & (ld[..., 1] < 4) & (ld[..., 1] > -25)))
    if nc_s is not None:
        skyish |= view & (nc_s > 0.5) & (Ld > 80)
    near_s = None
    near_fill = None
    nr = getattr(_window_sky_fill, 'clip', None)
    if nr is not None:
        try:
            ng = geometry(np.repeat(nr[..., None].astype(np.float32), 3, 2))[..., 0]
            near_s = cv2.resize(ng, (sw, sh), interpolation=cv2.INTER_AREA)
            # near-white in the RAW (no usable detail) and not leaves: plain sky. Closed over the
            # speckle where the RAW flips between nearly-white and pure white
            nw_ = (near_s > 0.5).astype(np.uint8)
            nw_ = cv2.morphologyEx(nw_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            nw_ = cv2.morphologyEx(nw_, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            # (for the sky itself only where the RAW is near-white without closing, so the outline
            # of a rooftop unit keeps its washed-out top separate from the sky)
            # only when (nearly) the whole window is white in the RAW. When only parts are (a
            # washed-out rooftop unit, a few bright patches), those parts are objects, not sky.
            # decided on what the camera fully clipped (pure white), not just near-white
            fr_ = 0.0
            cm = getattr(_window_sky_fill, 'clipmap', None)
            if cm is not None:
                cmg = geometry(np.repeat(cm[..., None].astype(np.float32), 3, 2))[..., 0]
                cms = cv2.resize(cmg, (sw, sh), interpolation=cv2.INTER_AREA) > 0.5
                fr_ = float((cms & view).sum()) / float(max(view.sum(), 1))
            _wlog(f'window sky tint: {100 * fr_:.0f}% of the window is pure white in the RAW')
            if fr_ > 0.6:
                nw0 = cv2.morphologyEx((near_s > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                skyish = skyish | (nw0 & view & (ld[..., 1] > -8) & (Ld > 40) & (fl < 0.02))
                near_fill = nw_ & view & (ld[..., 1] > -8)
            else:
                near_s = None
        except Exception as e:
            _wlog(f'window sky tint: near-white map not usable ({e})')
    skyish = cv2.morphologyEx(skyish.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(skyish)
    core = np.zeros((sh, sw), bool)
    if n > 1:
        # the sky is the big smooth area; a grey rooftop unit or sign is a much smaller piece
        amax = float(st[1:, cv2.CC_STAT_AREA].max())
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] > max(sw * sh * 0.0003, 0.03 * amax):
                core |= lb == i
    if core.sum() < sw * sh * 0.002:
        _wlog('window sky tint: no window sky found')
        return img
    # its colour (the part that has some colour, not the white specks)
    if os.environ.get('HSH_TINT_DUMP'):
        np.savez(os.environ['HSH_TINT_DUMP'], sm=sm, sp=sp, view=view, skyish=skyish, core=core, fl=fl, ld=ld,
                 op=(op_s if op is not None else np.zeros_like(sp)))
    col = core & (Ld < 90)
    ref = np.median(ld[col], 0) if col.sum() > 100 else np.median(ld[core], 0)
    tgt = np.array(SKY_TINT_LAB, np.float32)
    if clean:
        # the view was rebuilt from the RAW, so its sky is smooth and pale. Shift every pixel by
        # how sky-like it is (colour key), the same amount everywhere: frond tips and edges mixed
        # with sky shift partly, so there are no light halos around palms or rooftop units.
        lab_f = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        ref_f = np.median(lab_f[cv2.resize(core.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0], 0)
        opf = cv2.resize(((op_s > 0.5) if op is not None else view).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        opf = cv2.erode((opf > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        dL = (lab_f[..., 0] - ref_f[0]) / 22.0
        da = (lab_f[..., 1] - ref_f[1]) / 9.0
        db = (lab_f[..., 2] - ref_f[2]) / 9.0
        key = np.clip(1.6 - np.sqrt(dL ** 2 + da ** 2 + db ** 2), 0, 1)
        # brighter-than-sky white (clipped) is sky too; green leaves never
        key = np.maximum(key, np.clip((lab_f[..., 0] - ref_f[0]) / 6.0, 0, 1) * (np.hypot(lab_f[..., 1], lab_f[..., 2]) < 10))
        # leaves never; their pale edges mixed with sky still do (smooth, by greenness and lightness)
        gate = np.clip((lab_f[..., 1] + 18) / 10, 0, 1)
        gate = np.maximum(gate, np.clip((lab_f[..., 0] - 78) / 10, 0, 1))
        key = key * gate
        # the sky must connect to the sky found (not a pale wall elsewhere in the window)
        cz = cv2.resize(cv2.dilate(core.astype(np.uint8), np.ones((25, 25), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST)
        key = cv2.GaussianBlur((key * opf * cz).astype(np.float32), (0, 0), 0.8)
        out = lab_f.copy()
        dlt = tgt - ref_f
        out[..., 0] = lab_f[..., 0] + key * dlt[0]
        out[..., 1] = lab_f[..., 1] + key * dlt[1]
        out[..., 2] = lab_f[..., 2] + key * dlt[2]
        _wlog(f'window sky tint (clean): sky Lab {np.round(ref_f).tolist()} -> {list(SKY_TINT_LAB)}, {100 * float(key.mean()):.2f}% of photo')
        return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)
    # closeness to the old sky colour (full strength in the core and on white specks inside it)
    near = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    lab_f = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    lab_sm = lab_s
    d = np.sqrt(((lab_sm[..., 0] - ref[0]) / 18) ** 2 + ((lab_sm[..., 1] - ref[1]) / 9) ** 2 + ((lab_sm[..., 2] - ref[2]) / 9) ** 2)
    # partial shift only at the sky's own edge (leaf tips, frame edges): a grey object of the
    # same tone further in (a rooftop unit) keeps its own colour
    edge5 = cv2.dilate(core.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    a = np.clip(1.6 - d, 0, 1) * edge5 * view
    _TA.append(('0', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    white = (lab_sm[..., 0] > 85) & (np.hypot(lab_sm[..., 1], lab_sm[..., 2]) < 12)
    # white specks / blobs inside the sky (not white objects): enclosed by sky or touching it
    wb = (white & near & view).astype(np.uint8)
    nw, lw, stw, _ = cv2.connectedComponentsWithStats(wb)
    ring = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for i in range(1, nw):
        m = lw == i
        edge = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
        if near_fill is not None and edge.sum() and (core[edge].mean() > 0.6):
            a[m] = 1.0
            _TA.append(('1', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    # blotches inside the sky (clipped patches that came out grey/brown): flat, no colour of
    # their own, and mostly surrounded by sky (the rest by the window frame)
    # (dark window-frame strips count as frame, so they don't join every blotch into one piece;
    # bright busy edges just inside the frame too)
    dark = Ld < 40
    edge_busy = (fl >= 0.03) & ~core
    cloud_s = np.zeros((sh, sw), np.float32)
    hole = view & ~core & ~dark & ~edge_busy
    carea = float(core.sum())
    nh, lh, sth, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8))
    frame = ~view | dark | edge_busy
    for i in range(1, nh):
        m = lh == i
        # what lies around it, looking past its own busy outline and the dark frame bars
        ring = cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~m
        valid = ring & ~edge_busy & ~dark
        if valid.sum() < 10:
            continue
        fc = float(core[valid].mean()); fo = float((~view)[valid].mean())
        if os.environ.get('HSH_TINT_DEBUG') and sth[i, cv2.CC_STAT_AREA] > 30:
            print('[tint] hole', i, int(sth[i, cv2.CC_STAT_AREA]), 'fc %.2f fo %.2f fl %.3f a %.1f' % (fc, fo, float(np.median(fl[m])), float(np.median(ld[..., 1][m]))))
        if (near_fill is not None and fc > 0.6 and fc + fo > 0.9 and float(np.median(fl[m])) < 0.02
                and float(np.median(ld[..., 1][m])) > -8 and sth[i, cv2.CC_STAT_AREA] < 0.2 * carea):
            # the blotch and its outline
            m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & view & ~dark
            cloud_s[m] = 1.0
            a[m] = 1.0
            _TA.append(('2', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    # gaps and outlines left inside the sky (blotch edges, specks, halos): close the sky over
    # them, except over leaves (green) and dark things (frame bars, trunks in shade)
    kc = max(7, sw // 150) | 1
    if near_fill is not None and float(near_fill.sum()) > 0.6 * float(max(view.sum(), 1)):
        # nearly the whole window is white in the RAW: no objects to protect, close widely
        kc = max(9, sw // 40) | 1
    closed = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))) > 0
    allwhite = near_fill is not None and float(near_fill.sum()) > 0.6 * float(max(view.sum(), 1))
    view_c = view
    if allwhite and op is not None:
        view_c = view | ((op_s > 0.5) & (Ld > 20))      # the whole opening, AI or not
    keep_own = (ld[..., 1] < -8) | ((Ld < 45) & ~(allwhite & (Ld > 20))) | ~view_c
    if not allwhite:
        keep_own = cv2.dilate(keep_own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    a = np.maximum(a, (closed & ~keep_own).astype(np.float32))
    _TA.append(('3', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    if allwhite and op is not None:
        # nearly the whole window is white in the RAW: any light, colourless part of the opening
        # next to it is sky too (corners where the recovery left a grey patch)
        fillw = (op_s > 0.5) & (Ld > 45) & (ld[..., 1] > -8) & \
            (cv2.dilate(near_fill.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        a = np.maximum(a, fillw.astype(np.float32))
        _TA.append(('4', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
        # last dark specks: tiny, and surrounded by sky
        sd = ((op_s > 0.5) & (a < 0.5)).astype(np.uint8)
        nS, lS, stS, _ = cv2.connectedComponentsWithStats(sd)
        if nS > 1:
            asky = cv2.blur((a >= 0.5).astype(np.float32), (9, 9))
            meanS = np.bincount(lS.ravel(), weights=asky.ravel(), minlength=nS) / np.maximum(stS[:, cv2.CC_STAT_AREA], 1)
            okS = (stS[:, cv2.CC_STAT_AREA] < max(40, sw * sh // 40000)) & (meanS > 0.6)
            okS[0] = False
            a = np.maximum(a, okS[lS].astype(np.float32))
            _TA.append(('5', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    a = np.maximum(a, core.astype(np.float32))
    _TA.append(('6', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    if near_fill is not None:
        # everything the RAW recorded as (nearly) white inside the window and next to the sky is
        # sky, including the grey specks where it flips between nearly-white and white
        # (only patches that are mostly sky already, or tiny specks: the washed-out top of a
        # rooftop unit is near-white too, but it is its own thing)
        nf = (near_fill & near).astype(np.uint8)
        nF, lF, stF, _ = cv2.connectedComponentsWithStats(nf)
        if nF > 1:
            ov = np.bincount(lF.ravel(), weights=core.ravel().astype(np.float64), minlength=nF)
            okF = (ov / np.maximum(stF[:, cv2.CC_STAT_AREA], 1) > 0.5) | (stF[:, cv2.CC_STAT_AREA] < 40)
            if float(near_fill.sum()) > 0.6 * float(max(view.sum(), 1)):
                # nearly the whole window is white in the RAW: all of it is sky
                okF[:] = True
            okF[0] = False
            a = np.maximum(a, okF[lF].astype(np.float32))
            _TA.append(('7', a.copy())) if os.environ.get('HSH_TINT_DUMPA') else None
    cm2 = getattr(_window_sky_fill, 'clipmap', None)
    if cm2 is not None and near_fill is None:
        # partly-white windows: the speckle of pure-white pixels where the sky meets the
        # horizon is sky (it sits among sky on most sides); a washed-out rooftop unit is not
        try:
            cg2 = geometry(np.repeat(cm2[..., None].astype(np.float32), 3, 2))[..., 0]
            cs2 = cv2.resize(cg2, (sw, sh), interpolation=cv2.INTER_AREA) > 0.3
            skyn = cv2.blur((a >= 0.5).astype(np.float32), (11, 11))
            spk = cs2 & view & (skyn > 0.45) & (Ld > 40)
            spk = cv2.dilate(spk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & view & (Ld > 40) & (ld[..., 1] > -8)
            a = np.maximum(a, spk.astype(np.float32))
        except Exception as e:
            _wlog(f'window sky tint: speckle fill skipped ({e})')
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    if os.environ.get('HSH_TINT_DUMPA'):
        np.savez(os.environ['HSH_TINT_DUMPA'], **{'s' + n: v for n, v in _TA})
    af = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    # new colour: target sky blue, keeping a little of the old lightness variation
    Lr = cv2.GaussianBlur(cv2.resize(np.where(core & (Ld < 90), Ld, ref[0]).astype(np.float32), (w, h)), (0, 0), 25)
    L = lab_f[..., 0]
    det = 0.35
    if near_s is not None:
        det = 0.35 * (1 - np.clip(cv2.resize(cv2.GaussianBlur(near_s, (0, 0), 3), (w, h)), 0, 1))
    Ln = tgt[0] + det * (np.minimum(L, 92) - Lr) + (Lr - ref[0]) * 0.3 * (det / 0.35)
    out = lab_f.copy()
    out[..., 0] = L + af * (Ln - L)
    out[..., 1] = lab_f[..., 1] + af * (tgt[1] - lab_f[..., 1])
    out[..., 2] = lab_f[..., 2] + af * (tgt[2] - lab_f[..., 2])
    # the rest of the view (palms, roofs, walls, units): like the editor, darker and richer than
    # the recovery leaves it (it comes out light and a little blue). Lightness pulled down toward
    # Raj's (palms ~L50, brick ~L41), the blue cast removed, colour a touch stronger.
    vk = os.environ.get('HSH_VIEW_DEPTH', '1,0,1' if clean else '0.5,6,1.2').split(',')
    vg, vb, vc = float(vk[0]), float(vk[1]), float(vk[2])
    vsrc = (op_s > 0.5) if op is not None else view          # the whole opening, not just the AI's sky
    vsrc = cv2.erode(vsrc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    vw = cv2.resize(cv2.GaussianBlur(vsrc, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_LINEAR)
    vm = np.clip(vw, 0, 1) * (1 - np.clip(af, 0, 1))
    Lv = 20 + (out[..., 0] - 20) * vg
    Lv = np.where(out[..., 0] < 20, out[..., 0], Lv)
    out[..., 0] = out[..., 0] + vm * (Lv - out[..., 0])
    out[..., 1] = out[..., 1] * (1 + vm * (vc - 1))
    out[..., 2] = (out[..., 2] + vm * vb) * (1 + vm * (vc - 1))
    _wlog(f'window sky tint: {100 * float(a.mean()):.2f}% of the photo, sky Lab {np.round(ref).tolist()} -> {list(SKY_TINT_LAB)}')
    res = np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)
    # the recovered view comes out crunchy (sharpened specks on fronds, hard edges): smooth it a
    # little with an edge-preserving filter, like a clean editor's window
    try:
        ys_, xs_ = np.nonzero(vm > 0.05)
        if len(ys_):
            y0_, y1_ = max(0, ys_.min() - 8), min(h, ys_.max() + 9)
            x0_, x1_ = max(0, xs_.min() - 8), min(w, xs_.max() + 9)
            crop = res[y0_:y1_, x0_:x1_]
            d_ = max(5, int(round(w / 1200))) | 1
            sm_ = cv2.bilateralFilter(crop, d_, 0.08, d_ * 1.5)
            sm_ = cv2.medianBlur((sm_ * 255).astype(np.uint8), 3).astype(np.float32) / 255
            k_ = float(os.environ.get('HSH_VIEW_SMOOTH', '0' if clean else '0.7'))
            if k_ <= 0:
                raise RuntimeError('not needed')
            mm_ = (vm[y0_:y1_, x0_:x1_] * k_)[..., None]
            res[y0_:y1_, x0_:x1_] = crop + mm_ * (sm_ - crop)
    except Exception as e:
        _wlog(f'window sky tint: view smoothing skipped ({e})')
    return res


def _window_sky_replace(img, core_s, view_s, sw, sh):
    """Sky in a window replaced by a clean blue sky; palm fronds, branches and rooftops in front
    keep crisp edges (same matte as the exterior sky). Stays inside the window view."""
    core_s = core_s.astype(np.uint8)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(core_s)
    keep = np.zeros_like(core_s)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > sw * sh * 0.0005:
            keep[lab_ == i] = 1
    if keep.sum() == 0:
        return None
    h, w = img.shape[:2]
    alpha, sold = _sky_alpha(img, keep, solid_tex=0.045)
    # grey things in front of the sky (rooftop units, poles, roofs) are not see-through: neutral
    # pixels outside the detected sky, a bit darker than it, keep their own look
    core_f = cv2.resize(cv2.dilate(keep, np.ones((3, 3), np.uint8)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    for y0_ in range(0, h, 512):
        y1_ = min(h, y0_ + 512)
        lab = cv2.cvtColor(np.clip(img[y0_:y1_], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        neutral = np.clip((8 - np.hypot(lab[..., 1], lab[..., 2])) / 4, 0, 1)
        darker = np.clip((sold[y0_:y1_].mean(2) - 0.02 - img[y0_:y1_].mean(2)) / 0.04, 0, 1)
        alpha[y0_:y1_] *= 1 - neutral * darker * (1 - core_f[y0_:y1_])
    win = (view_s > 0.5).astype(np.float32)
    win = cv2.resize(cv2.GaussianBlur(win, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = alpha * win
    ys, xs = np.nonzero(alpha > 0.02)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sky = _load_sky(max(8, y1 - y0), max(8, x1 - x0), 1)
    a3 = alpha[y0:y1, x0:x1, None]
    sub = img[y0:y1, x0:x1]
    so = sold[y0:y1, x0:x1]
    so = so + a3 ** 3 * np.maximum(sub - so, 0)       # all of the old sky's brightness goes
    out = img.copy()
    out[y0:y1, x0:x1] = np.clip(sub + a3 * (sky - so), 0, 1)
    print(f'[window] window sky replaced on {100 * float((alpha > 0.5).mean()):.2f}% of the photo')
    return out


def process_set(bracket_set, preview_width=1200):
    """bracket_set: list of dicts from group_brackets().

    Returns (final uint8 RGB full size, before-preview uint8 RGB, after-preview uint8 RGB).
    """
    items = sorted(bracket_set, key=lambda it: -(it['exposure'] or 0))  # brightest first
    frames = []
    _merge_ext.single_lin = None
    _scene_labels.sky = None
    _scene_labels.sky_only = None
    _window_blend.noclip = None
    _window_sky_fill.one_shot = False
    _window_sky_fill.synth = False
    _window_sky_fill.tint = False
    _window_sky_fill.clip = None
    _window_sky_fill.clipmap = None
    _window_sky_fill.lin = None
    lensp = lenscorr.profile_for(items[0])
    _merge_ext.single_clip = None
    _merge_ext.single_headroom = 0.0
    for it in items:
        lin = raw_io.load_linear(it['path'])
        if len(items) == 1:
            # what the sensor recorded as pure white, measured on the untouched RAW (the corner
            # correction below lifts the edges above the sensor's maximum)
            # the sensor's white level differs by camera (S1 ~1.0, S5 II 0.625 here): if many
            # pixels pile up at the photo's own maximum, that plateau is the white level
            mch = lin.max(2)
            top = float(mch[::3, ::3].max())
            wl = top if float((mch[::3, ::3] >= top * 0.995).mean()) > 0.001 else 1.0
            _merge_ext.single_clip = mch >= min(wl, 1.0) * 0.995
            # highlight headroom: how much of what shows as white in the photo still has real data
            # in the RAW (S1 files: lots, the view can be recovered; S5 II files here: none, all
            # of it is sensor-clipped, so only a new sky helps)
            m3 = mch[::3, ::3]
            whites = float((m3 > 0.625).sum())
            _merge_ext.single_headroom = float(((m3 > 0.7) & (m3 < min(wl, 1.0) * 0.995)).sum()) / max(whites, 1.0)
            _merge_ext.single_near = mch >= min(wl, 1.0) * 0.8
            del mch, m3
        if lensp is not None and os.environ.get('HSH_LENS_VIG', '1') != '0':
            lin = lensp.devignette(lin)  # dark corners, fixed on the RAW light values
        if len(items) == 1:
            # one photo, no brackets: keep the RAW's highlight headroom (bright stucco, sky)
            # instead of clipping it at the 1.6x display exposure
            sl = (lin * 1.6).astype(np.float32)
            # each colour channel clips at a different level (white balance gains); above the
            # lowest one the colour is false (green/yellow blotches on bright stucco), so cap
            # all channels there: blown spots go neutral white, everything below keeps detail
            _merge_ext.single_lin = sl
            del sl
        frames.append(np.clip(_srgb_gamma(np.clip(lin * 1.6, 0, 1)), 0, 1).astype(np.float32))
        del lin
        gc.collect()
    # make all frames the same size (some cameras vary by a few pixels)
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    frames = [f[:h, :w] for f in frames]
    mid = frames[len(frames) // 2].copy()
    kind, _ = _scene_kind(frames, items)
    if kind == 'exterior':
        if len(frames) > 1:
            frames = _align(frames)
        img, geometry = _process_exterior(frames, items)
        del frames
        gc.collect()
        return _outputs(img, geometry, mid, h, w, preview_width)
    if INTERIOR_V2:
        if len(frames) > 1:
            frames = _align(frames)
        elif getattr(_merge_ext, 'single_lin', None) is not None:
            sc_ = getattr(_merge_ext, 'single_clip', None)
            mode = os.environ.get('HSH_SINGLE_SYNTH', 'auto')
            if mode == 'auto':
                hr = getattr(_merge_ext, 'single_headroom', 0.0)
                # no headroom (sky clipped in the camera): still recover the view from the RAW,
                # then give the clipped sky its colour back
                if hr <= 0.03:
                    _window_sky_fill.tint = True
                mode = '1'
                print(f'[single] highlight headroom {hr:.2f}: window view recovered from the RAW' + (', sky colour restored' if hr <= 0.03 else ''))
            if mode in ('1', '2'):
                if getattr(_window_sky_fill, 'tint', False):
                    _window_sky_fill.lin = _merge_ext.single_lin[:h, :w].astype(np.float16)
                frames, items = _single_raw_frames(frames, items, _merge_ext.single_lin[:h, :w],
                                                   None if sc_ is None else sc_[:h, :w])
                _merge_ext.single_lin = None
                _window_sky_fill.one_shot = mode == '2'
                _window_sky_fill.synth = True
                if getattr(_window_sky_fill, 'tint', False) and os.environ.get('HSH_TINT_NOCLIP', '0') != '1':
                    # the sky gets its colour later anyway: let the darker versions cover the
                    # camera-white patches too, so the sky comes out one even tone (no white
                    # specks or grey blotches with outlines)
                    _window_blend.noclip = None
                    # camera-white patches in the sky are clouds: they are painted white later
                    nr_ = getattr(_merge_ext, 'single_near', None)
                    _window_sky_fill.clip = None if nr_ is None else nr_[:h, :w].copy()
                    _window_sky_fill.clipmap = None if sc_ is None else sc_[:h, :w].copy()
            else:
                # one shot: the photo as the camera took it; the window sky is replaced later
                clipped = np.zeros((h, w), bool) if sc_ is None else sc_[:h, :w]
                _window_blend.noclip = cv2.GaussianBlur(clipped.astype(np.float32), (0, 0), 1.5)
                _window_sky_fill.one_shot = True
        img, geometry = _process_interior(frames, items)
        del frames
        gc.collect()
        return _outputs(img, geometry, mid, h, w, preview_width)
    bright = dark_lin = None
    hl_detail = None
    if len(frames) > 1:
        frames = _align(frames)
        # windows = blown in a normal exposure too (with 4-5 brackets the brightest one also
        # blows out floor reflections, which are not windows)
        bright = frames[1 if len(frames) >= 4 else 0].max(2)
        dark_lin = _srgb_lin(frames[-1]) / 1.6
        # editor-style blend: brightest photo as the base, darker photos only where it is blown
        # (soft masks, same exposure) -> no halos around doors, no dark-bracket colour on floors
        lin, _ = _blend_render(frames)
        hl_detail = _radiance_detail(lin)
        fused = _to_display(lin)
        del lin
    else:
        fused = frames[0]
    del frames
    gc.collect()
    first = items[0]
    img, geometry = _finish(fused, first.get('model', ''), first.get('focal'), first)
    del fused
    gc.collect()
    if bright is not None:
        try:
            img = _recover_windows(img, geometry, bright, dark_lin)
        except Exception:  # never lose a photo over the window step
            pass
        try:
            img = _window_tint(img, geometry, bright)
        except Exception:
            pass
        try:
            img = _flare_tint(img, geometry, bright)
        except Exception:
            pass
        del bright, dark_lin
        gc.collect()
    img = _wood(img)
    img = _floor_reflections(img)
    img = _highlight_detail(img)
    img = _floor_clarity(img)
    if hl_detail is not None:
        try:
            img = _apply_highlight_detail(img, geometry, hl_detail)
        except Exception:
            pass
        del hl_detail
    img = _soft_contrast(img)
    try:
        img = _deflare(img)
    except Exception:
        pass
    img = _white_surfaces(img)
    img = _wall_marks(img)
    return _outputs(img, geometry, mid, h, w, preview_width)


def _outputs(img, geometry, mid, h, w, preview_width):
    before = cv2.resize(geometry(mid), (preview_width, int(preview_width * h / w)), interpolation=cv2.INTER_AREA)
    out = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    after = cv2.resize(out, (preview_width, int(preview_width * out.shape[0] / out.shape[1])),
                       interpolation=cv2.INTER_AREA)
    return out, (before * 255 + 0.5).astype(np.uint8), after
