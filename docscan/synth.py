"""Synthetic "photographed page" generator with exact corner ground truth.

A flat A4 page is rendered, placed on a 3D plane and projected through a
pinhole camera, so the four page corners in the photo are known exactly.
Photometric nuisances (lighting gradient, cast shadow, an occluding pen,
blur, sensor noise, JPEG compression) are applied after the geometry, so
they never move the ground-truth corners.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAGE_W, PAGE_H = 420, 594  # flat page render, A4 aspect ratio (1 : sqrt(2))
SCENE_W, SCENE_H = 960, 720  # simulated photo size
FOCAL_PX = 900.0

WORDS = (
    "model data image signal patient result method analysis network training "
    "feature value error sample report figure table system design review clinical "
    "pixel camera page scan contour edge corner light shadow noise filter robust "
    "measure baseline accuracy section summary appendix version update record"
).split()


@dataclass
class Scene:
    image: np.ndarray  # BGR uint8, SCENE_H x SCENE_W
    corners: np.ndarray  # (4, 2) float32, page corners TL, TR, BR, BL in image pixels
    page: np.ndarray  # clean flat page, grayscale uint8, PAGE_H x PAGE_W
    params: dict


def sample_params(rng: np.random.Generator, **fixed) -> dict:
    """Draw nuisance parameters from the base distribution; keyword args pin values."""
    params = {
        "tilt_deg": float(rng.uniform(0, 40) * rng.choice([-1, 1])),
        "roll_deg": float(rng.uniform(-25, 25)),
        "yaw_deg": float(rng.uniform(-12, 12)),
        "noise_sigma": float(rng.uniform(0, 12)),
        "blur_sigma": float(rng.uniform(0, 1.2)),
        "shadow": bool(rng.random() < 0.4),
        "occluder": bool(rng.random() < 0.3),
        "distractor": bool(rng.random() < 0.3),
        "jpeg_quality": int(rng.integers(60, 96)),
    }
    for key, value in fixed.items():
        if key == "tilt_deg":  # keep a random sign so both tilt directions are covered
            value = abs(value) * (1 if rng.random() < 0.5 else -1)
        params[key] = value
    return params


def render_page(rng: np.random.Generator) -> np.ndarray:
    """A plausible report page: title, wrapped paragraphs and a small table."""
    tint = rng.integers(244, 256)
    page = np.full((PAGE_H, PAGE_W, 3), tint, np.uint8)
    ink = (int(rng.integers(10, 40)),) * 3
    margin, y = 32, 56
    title = " ".join(rng.choice(WORDS, 3)).title()
    cv2.putText(page, title, (margin, y), cv2.FONT_HERSHEY_DUPLEX, 0.85, (90, 50, 20), 2, cv2.LINE_AA)
    y += 14
    cv2.line(page, (margin, y), (PAGE_W - margin, y), (120, 120, 120), 1, cv2.LINE_AA)
    y += 26

    def paragraph(y: int, n_lines: int) -> int:
        for _ in range(n_lines):
            line, x = [], margin
            while True:
                word = str(rng.choice(WORDS))
                (w, _), _ = cv2.getTextSize(word + " ", cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                if x + w > PAGE_W - margin:
                    break
                line.append(word)
                x += w
            cv2.putText(page, " ".join(line), (margin, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
            y += 17
        return y + 10

    y = paragraph(y, int(rng.integers(5, 8)))
    # table
    rows, cols = 4, 3
    cell_w, cell_h = (PAGE_W - 2 * margin) // cols, 22
    for r in range(rows + 1):
        cv2.line(page, (margin, y + r * cell_h), (margin + cols * cell_w, y + r * cell_h), (110, 110, 110), 1)
    for c in range(cols + 1):
        cv2.line(page, (margin + c * cell_w, y), (margin + c * cell_w, y + rows * cell_h), (110, 110, 110), 1)
    for r in range(rows):
        for c in range(cols):
            txt = str(rng.choice(WORDS)) if r == 0 else f"{rng.uniform(0, 1):.3f}"
            cv2.putText(page, txt, (margin + c * cell_w + 6, y + r * cell_h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ink, 1, cv2.LINE_AA)
    y += rows * cell_h + 26
    y = paragraph(y, int(rng.integers(6, 10)))
    cv2.putText(page, f"page {int(rng.integers(1, 40))}", (PAGE_W // 2 - 22, PAGE_H - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1, cv2.LINE_AA)
    return page


def random_background(rng: np.random.Generator, distractor: bool) -> np.ndarray:
    """Desk-like background: colour gradient, low-frequency texture and clutter."""
    c1, c2 = rng.integers(40, 200, 3), rng.integers(40, 200, 3)
    t = np.linspace(0, 1, SCENE_W, dtype=np.float32)[None, :, None]
    bg = (c1 * (1 - t) + c2 * t).astype(np.float32) * np.ones((SCENE_H, 1, 1), np.float32)
    texture = cv2.resize(rng.normal(0, 18, (SCENE_H // 24, SCENE_W // 24)).astype(np.float32),
                         (SCENE_W, SCENE_H), interpolation=cv2.INTER_CUBIC)
    bg = np.clip(bg + texture[..., None], 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(6, 13))):  # clutter: pens, mugs, folders
        color = tuple(int(v) for v in rng.integers(0, 230, 3))
        kind = rng.integers(0, 3)
        if kind == 0:
            p1 = rng.integers(0, [SCENE_W, SCENE_H])
            p2 = p1 + rng.integers(-220, 220, 2)
            cv2.rectangle(bg, tuple(int(v) for v in p1), tuple(int(v) for v in p2), color, -1, cv2.LINE_AA)
        elif kind == 1:
            c = rng.integers(0, [SCENE_W, SCENE_H])
            cv2.circle(bg, tuple(int(v) for v in c), int(rng.integers(15, 90)), color, -1, cv2.LINE_AA)
        else:
            p1 = rng.integers(0, [SCENE_W, SCENE_H])
            p2 = rng.integers(0, [SCENE_W, SCENE_H])
            cv2.line(bg, tuple(int(v) for v in p1), tuple(int(v) for v in p2), color,
                     int(rng.integers(2, 10)), cv2.LINE_AA)
    if distractor:  # a second, partly visible light sheet (receipt / napkin)
        x, y = int(rng.integers(0, SCENE_W - 150)), int(rng.integers(0, SCENE_H - 120))
        w, h = int(rng.integers(90, 200)), int(rng.integers(70, 180))
        cv2.rectangle(bg, (x, y), (x + w, y + h), (int(rng.integers(215, 245)),) * 3, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(bg, (3, 3), 0)


def _rotation(tilt: float, yaw: float, roll: float) -> np.ndarray:
    a, b, c = np.radians([tilt, yaw, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rx @ ry @ rz


def project_page(rng: np.random.Generator, params: dict, margin: int = 12) -> np.ndarray:
    """Project the A4 page (21 x 29.7 cm) through a pinhole camera; retry until it fits the frame."""
    w, h = 21.0, 29.7
    plane = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    rot = _rotation(params["tilt_deg"], params["yaw_deg"], params["roll_deg"])
    for attempt in range(200):
        dist = rng.uniform(48, 60) + attempt * 0.15  # step back if the page keeps leaving the frame
        shift = rng.uniform(-3, 3, 2)
        cam = plane @ rot.T + np.array([shift[0], shift[1], dist])
        uv = FOCAL_PX * cam[:, :2] / cam[:, 2:3] + np.array([SCENE_W / 2, SCENE_H / 2])
        inside = (uv[:, 0] > margin) & (uv[:, 0] < SCENE_W - margin) & (uv[:, 1] > margin) & (uv[:, 1] < SCENE_H - margin)
        if inside.all():
            return uv.astype(np.float32)
    raise RuntimeError("could not place the page inside the frame")


def _soft_mask(polygon: np.ndarray, blur: int) -> np.ndarray:
    mask = np.zeros((SCENE_H, SCENE_W), np.float32)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1.0, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (blur, blur), 0)


def make_scene(seed: int, **fixed) -> Scene:
    """Build one synthetic photo. Same seed and overrides -> identical scene."""
    rng = np.random.default_rng(seed)
    params = sample_params(rng, **fixed)
    page = render_page(rng)
    corners = project_page(rng, params)
    bg = random_background(rng, params["distractor"])

    src = np.float32([[0, 0], [PAGE_W - 1, 0], [PAGE_W - 1, PAGE_H - 1], [0, PAGE_H - 1]])
    hom = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(page, hom, (SCENE_W, SCENE_H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.ones((PAGE_H, PAGE_W), np.float32), hom, (SCENE_W, SCENE_H))[..., None]
    img = (warped * alpha + bg * (1 - alpha)).astype(np.float32)

    # lighting gradient across the frame
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:SCENE_H, 0:SCENE_W].astype(np.float32)
    ramp = (np.cos(angle) * xx / SCENE_W + np.sin(angle) * yy / SCENE_H)
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    lo, hi = rng.uniform(0.65, 0.9), rng.uniform(1.0, 1.1)
    img *= (lo + (hi - lo) * ramp)[..., None]

    if params["shadow"]:  # soft cast shadow (hand / phone) entering from one side
        cx, cy = corners.mean(axis=0)
        side = rng.integers(0, 4)
        reach = rng.uniform(0.25, 0.6)
        if side == 0:
            poly = np.array([[0, 0], [cx + (rng.uniform(-1, 1)) * 200, 0], [cx * reach + 80, SCENE_H], [0, SCENE_H]])
        elif side == 1:
            poly = np.array([[SCENE_W, 0], [SCENE_W - (SCENE_W - cx) * reach - 80, 0], [cx, SCENE_H], [SCENE_W, SCENE_H]])
        elif side == 2:
            poly = np.array([[0, 0], [SCENE_W, 0], [SCENE_W, cy * reach + 60], [0, cy * reach + rng.uniform(0, 160)]])
        else:
            poly = np.array([[0, SCENE_H], [SCENE_W, SCENE_H], [SCENE_W, SCENE_H - (SCENE_H - cy) * reach - 60], [0, cy]])
        darkness = rng.uniform(0.55, 0.8)
        img *= (1 - (1 - darkness) * _soft_mask(poly, 41))[..., None]

    img = np.clip(img, 0, 255).astype(np.uint8)

    if params["occluder"]:  # a pen lying across one page edge
        i = rng.integers(0, 4)
        t = rng.uniform(0.25, 0.75)
        p = corners[i] * (1 - t) + corners[(i + 1) % 4] * t
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(140, 260)
        d = np.array([np.cos(ang), np.sin(ang)]) * length / 2
        color = tuple(int(v) for v in rng.integers(10, 90, 3))
        cv2.line(img, tuple((p - d).astype(int)), tuple((p + d).astype(int)), color, int(rng.integers(9, 15)), cv2.LINE_AA)

    if params["blur_sigma"] > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), params["blur_sigma"])
    if params["noise_sigma"] > 0:
        noise = rng.normal(0, params["noise_sigma"], img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(params["jpeg_quality"])])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    gray_page = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    return Scene(image=img, corners=corners, page=gray_page, params=params)
