"""Render 12 grayscale views of one ModelNet10 triangle mesh."""

import math

import cv2
import numpy as np
from numba import njit


SIZE = 224
ANGLES = range(0, 360, 30)


def read_off(raw):
    """ModelNet10 uses OFF with three coordinates and triangular faces."""
    if not raw.startswith(b"OFF"):
        raise ValueError("Expected an OFF file")
    numbers = np.fromstring(raw[3:], dtype=np.float64, sep=" ")
    n, m = int(numbers[0]), int(numbers[1])
    end = 3 + 3 * n
    vertices = numbers[3:end].reshape(n, 3)
    faces = numbers[end:].reshape(m, 4).astype(np.int32)
    if not np.all(faces[:, 0] == 3) or faces[:, 1:].min() < 0 or faces[:, 1:].max() >= n:
        raise ValueError("Invalid triangle list")

    # Center the box and keep the same scale for all views of this object.
    vertices -= (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    vertices /= np.linalg.norm(vertices, axis=1).max()
    return vertices, faces[:, 1:].copy()


def camera(angle, elevation=30):
    """The camera axes point right, down, and toward the camera."""
    a, e = np.radians([angle, elevation])
    right = np.array([np.cos(a), np.sin(a), 0])
    toward = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)])
    down = np.cross(right, toward)
    return np.array([right, down, toward])


@njit(cache=True, nogil=True)
def draw_triangles(points, faces, width):
    """Use barycentric coordinates to interpolate depth inside each triangle."""
    image = np.full((width, width), 255, np.uint8)
    depth = np.full((width, width), -np.inf)
    for a, b, c in faces:
        x, y, z = points[a]
        ux, uy, uz = points[b, 0] - x, points[b, 1] - y, points[b, 2] - z
        vx, vy, vz = points[c, 0] - x, points[c, 1] - y, points[c, 2] - z
        # Cross product of the edges. nz is also the projected double area.
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        if abs(nz) < 1e-9:
            continue
        # Some OFF faces have reversed normals. Light both sides consistently.
        length = math.sqrt(nx*nx + ny*ny + nz*nz)
        light = abs(-0.36 * nx - 0.48 * ny + 0.80 * nz) / length
        gray = int(46 + 173 * light)

        left = max(0, math.ceil(min(x, x + ux, x + vx)))
        right = min(width - 1, math.floor(max(x, x + ux, x + vx)))
        top = max(0, math.ceil(min(y, y + uy, y + vy)))
        bottom = min(width - 1, math.floor(max(y, y + uy, y + vy)))
        for j in range(top, bottom + 1):
            for i in range(left, right + 1):
                s = ((i - x) * vy - (j - y) * vx) / nz
                t = (ux * (j - y) - uy * (i - x)) / nz
                if s >= -1e-9 and t >= -1e-9 and s + t <= 1 + 1e-9:
                    d = z + s * uz + t * vz
                    if d > depth[j, i]:
                        image[j, i] = gray
                        depth[j, i] = d
    return image


def render(raw, angles=ANGLES):
    vertices, faces = read_off(raw)
    views = []
    width = 2 * SIZE
    for angle in angles:
        # Orthographic projection. Keep z in pixel units for lighting and depth.
        p = (vertices @ camera(angle).T) * (0.47 * width)
        p[:, :2] += (width - 1) / 2
        large = draw_triangles(p, faces, width)
        views.append(cv2.resize(large, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(views)
