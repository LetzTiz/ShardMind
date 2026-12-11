"""Synthetic broken vessels with known solution, for testing the assembly.

make_case() returns a "photo" of scattered fragments on a light background,
the per-fragment masks/crops, and the ground-truth transform of every
fragment from its photo position back into the original object.
"""
import numpy as np
import cv2


def _smooth_noise(h, w, scale, rng):
    small = rng.standard_normal((max(2, h // scale + 2), max(2, w // scale + 2))).astype(np.float32)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return big / (big.std() + 1e-6)


def make_surface(h, w, decorated, rng):
    """Fired-clay surface: base colour, mottling, grain; optional decoration."""
    base = np.array(rng.choice([[70, 110, 170], [60, 95, 150], [95, 130, 175], [55, 75, 115], [85, 120, 160]]), np.float32)  # BGR clay tones
    img = np.ones((h, w, 3), np.float32) * base
    img += _smooth_noise(h, w, 60, rng)[:, :, None] * 10
    img += _smooth_noise(h, w, 12, rng)[:, :, None] * 5
    img += rng.standard_normal((h, w, 1)).astype(np.float32) * 4
    if decorated:
        style = rng.integers(0, 3)
        dark = base * 0.45
        light = np.minimum(base * 1.5 + 30, 245)
        if style == 0:      # painted horizontal bands
            for _ in range(rng.integers(3, 6)):
                y = rng.integers(0, h)
                th = int(rng.integers(6, 18))
                col = dark if rng.random() < 0.6 else light
                cv2.line(img, (0, int(y)), (w, int(y + rng.integers(-40, 40))), col.tolist(), th, cv2.LINE_AA)
        elif style == 1:    # incised wavy lines (Linearbandkeramik-like)
            xs = np.arange(0, w, 4)
            for k in range(rng.integers(3, 6)):
                y0 = rng.integers(40, h - 40)
                amp = rng.integers(15, 45)
                per = rng.integers(120, 260)
                ys = y0 + amp * np.sin(2 * np.pi * xs / per + k)
                pts = np.stack([xs, ys], 1).astype(np.int32)
                cv2.polylines(img, [pts], False, (dark * 0.9).tolist(), 3, cv2.LINE_AA)
        else:               # stamped dots and a zig-zag band
            for _ in range(rng.integers(40, 90)):
                c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                cv2.circle(img, c, int(rng.integers(3, 7)), dark.tolist(), -1, cv2.LINE_AA)
            y = rng.integers(60, h - 60)
            zz = np.array([[x, y + (25 if (x // 40) % 2 else -25)] for x in range(0, w + 40, 40)], np.int32)
            cv2.polylines(img, [zz], False, light.tolist(), 8, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


def fracture(object_mask, n_frag, rng, roughness=14.0):
    """Split a mask into n_frag pieces with jagged, fractal-like break lines."""
    h, w = object_mask.shape
    ys, xs = np.nonzero(object_mask)
    seeds = []
    min_d = np.sqrt(len(xs) / n_frag) * 0.55
    tries = 0
    while len(seeds) < n_frag and tries < 5000:
        k = rng.integers(0, len(xs))
        p = np.array([xs[k], ys[k]], float)
        if all(np.linalg.norm(p - s) > min_d for s in seeds):
            seeds.append(p)
        tries += 1
    seeds = np.array(seeds)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    wx = gx + roughness * (_smooth_noise(h, w, 40, rng) + 0.5 * _smooth_noise(h, w, 9, rng))
    wy = gy + roughness * (_smooth_noise(h, w, 40, rng) + 0.5 * _smooth_noise(h, w, 9, rng))
    d = (wx[None] - seeds[:, 0, None, None]) ** 2 + (wy[None] - seeds[:, 1, None, None]) ** 2
    labels = np.argmin(d, axis=0)
    labels[object_mask == 0] = -1
    masks = []
    for k in range(len(seeds)):
        m = (labels == k).astype(np.uint8) * 255
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n < 2:
            continue
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == big).astype(np.uint8) * 255
        if m.sum() / 255 > 400:
            masks.append(m)
    return masks


def wear(mask, erosion, rng):
    """Abrade the edges: erosion by up to `erosion` px plus a few small chips."""
    m = mask.copy()
    if erosion > 0:
        r = float(rng.uniform(erosion * 0.5, erosion))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(r)) + 1,) * 2)
        m = cv2.erode(m, k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
            for _ in range(int(rng.integers(0, 4))):
                p = c[rng.integers(0, len(c))]
                cv2.circle(m, (int(p[0]), int(p[1])), int(rng.integers(2, 2 + 2 * erosion)), 0, -1)
    return m


def make_case(seed=0, n_frag=10, decorated=True, erosion=2, shape='plate', size=520, n_objects=1, roughness=14.0):
    """Build one test case. Returns dict(photo, frags, gt_pose, adjacency)."""
    rng = np.random.default_rng(seed)
    all_frags = []
    for obj in range(n_objects):
        h = w = size
        surface = make_surface(h, w, decorated, rng)
        om = np.zeros((h, w), np.uint8)
        if shape == 'plate':
            cv2.circle(om, (w // 2, h // 2), int(size * 0.46), 255, -1)
        else:  # body sherd area: irregular blob
            cv2.ellipse(om, (w // 2, h // 2), (int(w * 0.46), int(h * 0.36)), 0, 0, 360, 255, -1)
        masks = fracture(om, n_frag, rng, roughness=roughness)
        for m in masks:
            all_frags.append({'obj': obj, 'mask_full': m, 'surface': surface})

    # adjacency in the unbroken object (before wear)
    adj = set()
    k3 = np.ones((3, 3), np.uint8)
    for a in range(len(all_frags)):
        da = cv2.dilate(all_frags[a]['mask_full'], k3, iterations=2)
        for b in range(a + 1, len(all_frags)):
            if all_frags[a]['obj'] != all_frags[b]['obj']:
                continue
            shared = np.logical_and(da > 0, all_frags[b]['mask_full'] > 0).sum()
            if shared > 25:
                adj.add((a, b))

    # scatter on a photo
    pieces = []
    for f in all_frags:
        worn = wear(f['mask_full'], erosion, rng)
        x, y, bw, bh = cv2.boundingRect(worn)
        crop = f['surface'][y:y + bh, x:x + bw].copy()
        mcrop = worn[y:y + bh, x:x + bw].copy()
        ang = float(rng.uniform(0, 360))
        # rotate about crop centre into an enlarged canvas
        diag = int(np.ceil(np.hypot(bw, bh))) + 6
        M = cv2.getRotationMatrix2D((bw / 2, bh / 2), ang, 1.0)
        M[:, 2] += [(diag - bw) / 2, (diag - bh) / 2]
        rimg = cv2.warpAffine(crop, M, (diag, diag), flags=cv2.INTER_LINEAR)
        rmask = cv2.warpAffine(mcrop, M, (diag, diag), flags=cv2.INTER_NEAREST)
        # object coords -> rotated tile coords
        A = np.eye(3); A[:2] = M
        Tobj = A @ np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], float)
        pieces.append({'img': rimg, 'mask': rmask, 'T_obj_to_tile': Tobj, 'obj': f['obj']})

    # simple shelf packing with margins
    rng.shuffle(order := list(range(len(pieces))))
    W = 1400
    x = y = 30
    row_h = 0
    placements = {}
    for k in order:
        p = pieces[k]
        ys_, xs_ = np.nonzero(p['mask'])
        x0, x1, y0, y1 = xs_.min(), xs_.max(), ys_.min(), ys_.max()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if x + bw + 30 > W:
            x = 30
            y += row_h + 35
            row_h = 0
        placements[k] = (x - x0 + int(rng.integers(0, 12)), y - y0 + int(rng.integers(0, 12)))
        x += bw + 35 + int(rng.integers(0, 20))
        row_h = max(row_h, bh + 12)
    # shift so every tile lies inside the photo
    min_x = min(px for px, _ in placements.values())
    min_y = min(py for _, py in placements.values())
    placements = {k: (px - min_x + 10, py - min_y + 10) for k, (px, py) in placements.items()}
    W = max(placements[k][0] + pieces[k]['mask'].shape[1] for k in placements) + 10
    H = max(placements[k][1] + pieces[k]['mask'].shape[0] for k in placements) + 10
    photo = np.ones((H, W, 3), np.float32) * np.array([236, 238, 240], np.float32)
    photo += rng.standard_normal((H, W, 1)).astype(np.float32) * 2.5
    photo += _smooth_noise(H, W, 200, rng)[:, :, None] * 4
    frags = []
    gt_pose = []
    for k in range(len(pieces)):
        p = pieces[k]
        ox, oy = placements[k]
        h_, w_ = p['mask'].shape
        region = photo[oy:oy + h_, ox:ox + w_]
        m = (p['mask'][:, :, None] > 127).astype(np.float32)
        # soft shadow
        sh = cv2.GaussianBlur(p['mask'], (9, 9), 0)[:, :, None].astype(np.float32) / 255 * 18
        region -= sh * (1 - m)
        region[:] = region * (1 - m) + p['img'].astype(np.float32) * m
        T = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], float) @ p['T_obj_to_tile']
        gt_pose.append(T)  # object coords -> photo coords
        frags.append({'obj': p['obj'], 'origin': (ox, oy), 'mask': p['mask'], 'img_tile': p['img']})
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    for f in frags:
        ox, oy = f['origin']
        h_, w_ = f['mask'].shape
        f['img'] = photo[oy:oy + h_, ox:ox + w_].copy()
    return {'photo': photo, 'frags': frags, 'gt_pose': gt_pose, 'adjacency': adj}


def relative_gt(gt_pose, i, j):
    """Ground-truth transform mapping fragment j's photo coords onto fragment i's frame."""
    return gt_pose[i] @ np.linalg.inv(gt_pose[j])
