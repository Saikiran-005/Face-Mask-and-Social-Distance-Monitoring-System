"""Social-distance estimation from face boxes (pinhole camera model).

Depth of a face:   Z = f * W_real / w_px          (f = focal length in pixels)
Lateral position:  X = (cx - img_w/2) * Z / f
Distance between two people = Euclidean distance on the ground plane (X, Z).
"""
import math

import numpy as np


def focal_length_px(img_width, hfov_deg):
    return (img_width / 2) / math.tan(math.radians(hfov_deg) / 2)


def calibrate_focal(face_width_px, real_distance_m, real_face_width_m):
    """Optional: measure f from one photo taken at a known distance."""
    return face_width_px * real_distance_m / real_face_width_m


def faces_to_ground(boxes, img_width, focal_px, face_width_m):
    """-> array (N, 2) of (X, Z) in metres relative to the camera."""
    pts = []
    for x, _, w, _ in boxes:
        z = focal_px * face_width_m / max(w, 1)
        pts.append(((x + w / 2 - img_width / 2) * z / focal_px, z))
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def pairwise_distances(pts):
    if len(pts) < 2:
        return np.zeros((len(pts), len(pts)))
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def summarize(pts):
    """-> (avg nearest-neighbour distance, closest-pair distance); (None, None) if < 2 people."""
    if len(pts) < 2:
        return None, None
    d = pairwise_distances(pts)
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean()), float(d.min())
