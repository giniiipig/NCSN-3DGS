"""Aggregate RGB at projected 3D samples across calibrated cameras."""

import numpy as np



def sample_rgb(pixels, rgb):
    """Bilinear interpolation in COLMAP's half-pixel-center convention."""
    height, width = rgb.shape[:2]
    xy = np.clip(pixels - 0.5, 0.0, [width - 1, height - 1])
    ij = xy.astype(np.intp)
    x, y = ij.T
    rx, ry = np.minimum(x + 1, width - 1), np.minimum(y + 1, height - 1)
    wx, wy = (xy - ij).astype(np.float32).T
    top = rgb[y, x] + wx[:, None] * (rgb[y, rx] - rgb[y, x])
    bottom = rgb[ry, x] + wx[:, None] * (rgb[ry, rx] - rgb[ry, x])
    return top + wy[:, None] * (bottom - top)


def aggregate_rgb(points, views):
    """Return RGB mean, RGB variance and valid-view fraction per point."""
    rgb_sum = np.zeros((len(points), 3), dtype=np.float32)
    rgb_sq_sum = np.zeros_like(rgb_sum)
    count = np.zeros((len(points), 1), dtype=np.int32)
    for camera, rgb in views:
        pixels, _, valid = camera.project(points)
        values = sample_rgb(pixels[valid], rgb)
        rgb_sum[valid] += values
        rgb_sq_sum[valid] += values * values
        count[valid] += 1
    divisor = np.maximum(count, 1).astype(np.float32)
    mean = rgb_sum / divisor
    variance = np.maximum(rgb_sq_sum / divisor - mean * mean, 0)
    return np.concatenate((mean, variance, count.astype(np.float32) / len(views)), axis=-1)
