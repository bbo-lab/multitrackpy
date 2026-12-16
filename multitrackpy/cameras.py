"""Camera rig: thin wrapper around calibcamlib that works in undistorted "virtual pixel" coordinates.

All pose computations of multitrackpy are done in a per-camera pinhole plane: A detection at pixel (x, y) is
converted once (through calibcamlib, so distortion and sensor offsets are handled there) into a viewing direction d in
the camera frame, and then into virtual pixels u = f * d[:2] / d[2], with f being the mean focal length. Projecting a
3d point is then a plain pinhole projection, which is cheap and has a simple analytic Jacobian. Virtual pixels differ
from real pixels only by the lens distortion, so thresholds in "px" keep their meaning.
"""
from pathlib import Path

import numpy as np
import calibcamlib


DEFAULT_UNIT = 'cm'  # of calibrations that do not name theirs


class CameraRig:
    def __init__(self, camerasystem: calibcamlib.Camerasystem, offsets=None):
        self.camerasystem = camerasystem
        self.unit = camerasystem.unit or DEFAULT_UNIT
        self.n_cams = len(camerasystem.cameras)
        if offsets is None:
            offsets = np.zeros((self.n_cams, 2))
        self.offsets = np.asarray(offsets, dtype=float).reshape(self.n_cams, 2)

        for i_cam, cam in enumerate(camerasystem.cameras):
            model = cam['camera'].projection_model
            if model not in (None, 'perspective') or np.any(np.asarray(cam['camera'].xi) != 0):
                raise NotImplementedError(f"Camera {i_cam}: only perspective cameras (xi == 0) are supported.")

        # World -> cam: X_cam = X_world @ R.T + t
        self.R = np.array([np.asarray(cam['R'], dtype=float).reshape(3, 3) for cam in camerasystem.cameras])
        self.t = np.array([np.asarray(cam['t'], dtype=float).reshape(3) for cam in camerasystem.cameras])
        self.f = np.array([0.5 * (cam['camera'].A[0, 0] + cam['camera'].A[1, 1]) for cam in camerasystem.cameras])
        self.centers = -np.einsum('cij,ci->cj', self.R, self.t)  # camera positions in world coordinates

    @staticmethod
    def load(calibration_file, offsets=None):
        return CameraRig(calibcamlib.Camerasystem.load(Path(calibration_file)), offsets=offsets)

    def pixels_to_virtual(self, i_cam, xy):
        """Image pixels (..., 2) of camera i_cam -> undistorted virtual pixels (..., 2)."""
        xy = np.asarray(xy, dtype=float)
        if xy.size == 0:
            return np.zeros(xy.shape)
        d = self.camerasystem.cameras[i_cam]['camera'].sensor_to_space(xy.reshape(-1, 2), self.offsets[i_cam])
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = self.f[i_cam] * d[:, 0:2] / d[:, (2,)]
        return uv.reshape(xy.shape)

    def virtual_to_pixels(self, i_cam, uv):
        """Undistorted virtual pixels (..., 2) of camera i_cam -> image pixels (..., 2)."""
        uv = np.asarray(uv, dtype=float)
        if uv.size == 0:
            return np.zeros(uv.shape)
        X = np.ones((uv.reshape(-1, 2).shape[0], 3))
        X[:, 0:2] = uv.reshape(-1, 2) / self.f[i_cam]
        xy = self.camerasystem.cameras[i_cam]['camera'].space_to_sensor(X, self.offsets[i_cam])
        return np.asarray(xy)[:, 0:2].reshape(uv.shape)

    def virtual_to_rays(self, i_cam, uv):
        """Virtual pixels (N, 2) -> unit ray directions (N, 3) in world coordinates."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        d = np.concatenate((uv / self.f[i_cam], np.ones((uv.shape[0], 1))), axis=1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d @ self.R[i_cam]

    def project_virtual(self, X):
        """World points (..., 3) -> virtual pixels (n_cams, ..., 2) and depth (n_cams, ...)."""
        X = np.asarray(X, dtype=float)
        Xc = np.einsum('cij,...j->c...i', self.R, X) + self.t.reshape((self.n_cams,) + (1,) * (X.ndim - 1) + (3,))
        z = Xc[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = self.f.reshape((self.n_cams,) + (1,) * (X.ndim - 1) + (1,)) * Xc[..., 0:2] / z[..., None]
        return uv, z

    def project_pixels(self, X):
        """World points (N, 3) -> image pixels (n_cams, N, 2), including distortion. For output and plotting."""
        return np.asarray(self.camerasystem.project(np.asarray(X, dtype=float).reshape(-1, 3), self.offsets))
