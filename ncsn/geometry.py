"""COLMAP pinhole projection and world-space pixel rays."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    """World-to-camera transform with right/down/forward camera axes."""

    rotation: np.ndarray
    translation: np.ndarray
    focal: np.ndarray
    principal_point: np.ndarray
    width: int
    height: int

    @classmethod
    def from_colmap(cls, intrinsics, image, size):
        if intrinsics.model == "PINHOLE":
            fx, fy, cx, cy = intrinsics.params
        elif intrinsics.model == "SIMPLE_PINHOLE":
            fx, cx, cy = intrinsics.params
            fy = fx
        else:
            raise ValueError(f"Expected undistorted pinhole image, got {intrinsics.model}")
        width, height = size
        scale = np.array([width / intrinsics.width, height / intrinsics.height])
        return cls(
            image.qvec2rotmat(), image.tvec, np.array([fx, fy]) * scale,
            np.array([cx, cy]) * scale, width, height,
        )

    @property
    def center(self):
        return -self.rotation.T @ self.translation

    def project(self, points, *, near=1e-6):
        """Return (pixels, camera depth, in-frame positive-depth mask)."""
        points = np.asarray(points, dtype=np.float64)
        camera = points @ self.rotation.T + self.translation
        depth = camera[..., 2]
        in_front = np.isfinite(camera).all(axis=-1) & (depth > near)
        normalized = np.full_like(camera[..., :2], np.nan)
        np.divide(camera[..., :2], depth[..., None], out=normalized, where=in_front[..., None])
        pixels = normalized * self.focal + self.principal_point
        in_frame = ((pixels >= 0) & (pixels < [self.width, self.height])).all(axis=-1)
        return pixels, depth, in_front & in_frame

    def pixel_rays(self, pixels):
        """Return unit world-space directions through continuous image coordinates."""
        xy = (np.asarray(pixels, dtype=np.float64) - self.principal_point) / self.focal
        xyz = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
        world = xyz @ self.rotation
        return world / np.linalg.norm(world, axis=-1, keepdims=True)


def bearing_confidence(points, cameras):
    """Estimate camera geometry conditioning at candidate centers from input poses."""
    information = np.zeros((len(points), 3, 3))
    view_count = np.zeros(len(points), dtype=int)
    identity = np.eye(3)
    for camera in cameras:
        visible = camera.project(points)[2]
        offset = points[visible] - camera.center
        distance = np.linalg.norm(offset, axis=1)
        direction = offset / distance[:, None]
        projector = identity - direction[:, :, None] * direction[:, None, :]
        information[visible] += projector / distance[:, None, None] ** 2
        view_count += visible
    eigenvalues = np.linalg.eigvalsh(information)
    confidence = np.divide(
        eigenvalues[:, 0], eigenvalues[:, -1],
        out=np.zeros(len(points)), where=(view_count >= 2) & (eigenvalues[:, -1] > 0),
    )
    return np.clip(confidence, 0, 1)
