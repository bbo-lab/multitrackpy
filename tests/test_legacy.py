"""Tests of the legacy (MATLAB multitrack) method and of the export to MATLAB.

Run with pytest, or directly: python tests/test_legacy.py
"""
import tempfile
from pathlib import Path

import numpy as np
import scipy.io
from scipy import signal
from scipy.spatial.transform import Rotation

from multitrackpy import markedobjects, matlab_export, naming, objectmodel, results as tracker, textio, transformations
from multitrackpy.methods import legacy as matlabmode


def test_euler_angles():
    rng = np.random.default_rng(0)
    # R = D(yaw) C(pitch) B(roll) of pitchrollyaw2rotmat_dg is Rz(-yaw) Ry(-pitch) Rx(-roll)
    for _ in range(20):
        ea = rng.uniform(-np.pi, np.pi, 3)
        R = matlabmode.ea_to_matrix(ea)
        ref = Rotation.from_euler('ZYX', [-ea[2], -ea[0], -ea[1]]).as_matrix()
        assert np.allclose(R, ref, atol=1e-12)
        for sol in matlabmode.matrix_to_ea(R):
            assert np.allclose(matlabmode.ea_to_matrix(sol), R, atol=1e-9)
    # Sequences stay continuous where possible
    yaw = np.linspace(0, 3, 50)
    R = np.stack([matlabmode.ea_to_matrix([0.3, -0.2, y]) for y in yaw])
    ea = matlabmode.matrices_to_eas(R)
    assert np.allclose(ea, np.stack((np.full(50, 0.3), np.full(50, -0.2), yaw), axis=1), atol=1e-9)


def test_conv2_same():
    rng = np.random.default_rng(1)
    a = rng.uniform(size=(30, 41))
    for sd in (2.0, 1.25):  # kernels of even and odd length
        g = matlabmode._gauss_weights(sd)
        c = int(np.ceil((len(g) - 1) / 2))
        ref = signal.convolve2d(a, np.outer(g, g), mode='full')[c:c + a.shape[0], c:c + a.shape[1]]
        assert np.allclose(matlabmode.conv_same_1d(matlabmode.conv_same_1d(a, g, 0), g, 1), ref, atol=1e-12)


def _calc_im_e_literal(im, mask, ival, ledr):
    """Line by line transcription of calc_im_e.m (MATLAB indices kept, arrays are 1-based via offset)."""
    maxpixerror, edgeweight = 200, 0.1
    H, W = im.shape
    c = int(np.ceil(ledr))
    template = [(dx, dy) for dx in range(-c, c + 1) for dy in range(-c, c + 1) if np.hypot(dx, dy) <= ledr]
    weights = np.array([1 - (1 - edgeweight) * np.hypot(dx, dy) / ledr for dx, dy in template])
    weights /= weights.max()
    im_e = np.ones(im.shape) * len(template) * maxpixerror
    test = (im >= ival - maxpixerror) & mask
    points = set()
    for y, x in zip(*np.nonzero(test)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x1, y1 = x + dx + 1, y + dy + 1  # MATLAB indices
                if not (x1 < ledr + 1 or x1 > W - ledr or y1 < ledr + 1 or y1 > H - ledr):
                    points.add((y + dy, x + dx))
    for y, x in points:
        values = np.array([im[y + dy, x + dx] for dx, dy in template], dtype=float)
        im_e[y, x] = np.sum(np.clip(ival - values, 0, maxpixerror) * weights)
    return im_e


def test_error_image():
    rng = np.random.default_rng(2)
    o = matlabmode.get_default_legacy_opts()
    for ledr in (1.0, 2.0):
        o['ledsize_in_pixels'] = ledr
        img = rng.integers(0, 40, (60, 80)).astype(np.uint8)
        for y, x in ((0, 0), (20, 30), (22, 33), (59, 79), (40, 1)):  # LEDs, also at the image border
            img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = rng.integers(180, 256, img[max(y - 2, 0):y + 3,
                                                                                    max(x - 2, 0):x + 3].shape)
        med = np.full(img.shape, 20.0, dtype=np.float32)
        kernel = matlabmode._disc_kernel(ledr)
        n_active, region = matlabmode.error_region(img, med, o, kernel)
        mask = img > med + o['medoffset']
        assert n_active == np.count_nonzero(mask)
        gauss = matlabmode._gauss_weights(o['gfiltsd'])
        border = np.outer(matlabmode.conv_same_1d(np.ones(60), gauss, 0),
                          matlabmode.conv_same_1d(np.ones(80), gauss, 0))
        images = matlabmode.ErrorImages(img.shape, n_active, region, kernel[1] * 200.0, gauss, border)
        ref = _calc_im_e_literal(img, mask, o['gsvthresh'], ledr)
        assert np.allclose(images.raw, ref, atol=1e-3)
        c = int(np.ceil((len(gauss) - 1) / 2))
        ref_f = signal.convolve2d(ref, np.outer(gauss, gauss), mode='full')[c:c + 60, c:c + 80]
        assert np.allclose(images.filtered, ref_f, atol=1e-3)


def test_sampling_uses_matlab_indices():
    im = np.arange(20.0).reshape(4, 5)  # im[r, c] = 5 r + c
    ab = np.array([[1.0, 1.0], [2.5, 3.25], [0.5, 2.0], [5.0, 2.0], [4.9, 3.9]])
    m, v = matlabmode.sample(im, ab, one_based=True)
    assert list(m) == [True, True, False, False, True]
    # MATLAB element (row y, column x) is im[y - 1, x - 1]
    assert np.allclose(v, [0.0, 5 * 2.25 + 1.5, 5 * 2.9 + 3.9])
    m, v = matlabmode.sample(im, ab, one_based=False)
    assert list(m) == [True, False, True, False, False]
    assert np.allclose(v, [6.0, 10.5])


def test_matlab_export():
    rng = np.random.default_rng(3)
    n = 30
    R = Rotation.random(n, random_state=rng).as_matrix()
    t = rng.uniform(-20, 20, (n, 3))
    status = np.full(n, tracker.STATUS_OK, dtype=np.int8)
    for i in (4, 5, 17):
        R[i], t[i], status[i] = np.nan, np.nan, tracker.STATUS_FAILED
    model = objectmodel.ObjectModel(rng.uniform(-2, 2, (8, 3)))
    result = tracker.TrackingResult(
        fridx=np.arange(100, 100 + n), R=R, t=t, status=status, flags=np.zeros(n, dtype=np.uint8),
        quality={'score': np.where(status == 1, 20.0, np.nan).astype(np.float32),
                 'rms': np.where(status == 1, 0.5, np.nan).astype(np.float32)},
        match=None, n_cams=np.full(n, 4, dtype=np.int8), model=model, meta={'n_frames': 5000})
    with tempfile.TemporaryDirectory() as tmp:
        result.save(Path(tmp) / 'x_poses.csv', {'decimals_position': 8, 'decimals_rotation': 9})
        out = matlab_export.export(Path(tmp) / 'x_poses.csv')
        m = scipy.io.loadmat(out)
    ok = status == tracker.STATUS_OK
    assert list(m['frames'][0]) == list(np.arange(101, 101 + n)[ok])  # 1-based, only frames with pose
    assert m['T'].shape == (27, 3) and m['ea'].shape == (27, 3) and m['space_coord'].shape == (3, 8)
    assert np.allclose(m['T'], t[ok], atol=1e-7) and np.allclose(m['space_coord'].T, model.space_coords)
    assert np.allclose(matlabmode.eas_to_matrices(m['ea']), R[ok], atol=1e-7)
    assert np.all(m['detection_type'] == 5) and m['n_frames'][0, 0] == 5000
    assert [str(s[0]) for s in m['ledname'][0]] == list(model.led_names)
    assert 'xyplane_R' not in m and 'anatpoints' not in m


def _write_object(prefix, name, kind, coordinate_system, points):
    """An object with positions only, as it can come from elsewhere."""
    info = {'format': markedobjects.FORMAT, 'kind': kind, 'coordinate_system': coordinate_system,
            'points': {n: {'coords': None if xyz is None else [float(v) for v in xyz]} for n, xyz in points.items()}}
    textio.write_yaml(naming.object_file(prefix, name), info)
    return markedobjects.read_points(naming.object_file(prefix, name))


def test_matlab_export_of_marked_objects():
    """Against the definitions in MATLAB: zeroplane.m, getEyeCoordinates.m, getNoseCoordinates.m."""
    # Camera 1 looks along +z, down onto the plane; the points go counterclockwise as seen from the camera
    tilt = Rotation.from_euler('xy', [0.2, -0.1]).as_matrix()
    corners = np.array([[0, 0, 50], [0, 10, 50], [8, 10, 50], [8, 0, 50]], dtype=float)
    corners = corners @ tilt.T
    if np.cross(corners[1] - corners[0], corners[2] - corners[0])[2] > 0:  # z of world is towards the camera
        corners = corners[[0, 3, 2, 1]]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / 'x'
        assert matlab_export.xyplane_fields(prefix) == {} and matlab_export.anatomy_fields(prefix) == {}

        points = {f'p{k + 1}': xyz for k, xyz in enumerate(corners)}
        data = _write_object(prefix, 'floor', 'xyplane', naming.CAMERA_SYSTEM, {**points, 'p5': None})
        data = {**data, 'points': data['points'][:4], 'point_names': data['point_names'][:4], 'unit': 'cm'}
        transformations.save(transformations.from_object(data, None), prefix)
        m = matlab_export.xyplane_fields(prefix)
        # zeroplane.m: z away from camera 1, x from point 1 to point 2, origin in point 1
        z = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        z *= np.sign(z[2]) / np.linalg.norm(z)
        x = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
        R = np.stack((x, np.cross(z, x), z))
        assert np.allclose(m['xyplane_R'], R, atol=1e-6) and np.allclose(m['xyplane_T'][:, 0], -R @ corners[0], atol=1e-4)
        assert m['xyplane_T'].shape == (3, 1) and np.allclose(m['xyplane_p'], corners.T)

        eyes = {'eye_left': (1, 2, 3), 'eye_right': (1, -2, 3), 'nose': (4, 0, 2), 'ear': (-1, 2, 4), 'chin': None}
        _write_object(prefix, 'head', 'anatomy', naming.TRACKING_LEDS, eyes)
        m = matlab_export.anatomy_fields(prefix)
        found = dict(zip(m['anatpointnames'][0], m['anatpoints'].T.tolist()))
        assert found == {'le': [1, 2, 3], 're': [1, -2, 3], 'ln': [4, 0, 2], 'rn': [4, 0, 2], 'ear': [-1, 2, 4]}
        # A second one: the one that anat was made from counts
        other = _write_object(prefix, 'other', 'anatomy', naming.TRACKING_LEDS, {**eyes, 'nose': (5, 0, 2)})
        try:
            matlab_export.anatomy_fields(prefix)
            raise AssertionError("it is not clear which one to use")
        except ValueError:
            pass
        transformations.save(transformations.from_object({**other, 'unit': 'cm'}, None, 'none'), prefix)
        assert np.allclose(matlab_export.anatomy_fields(prefix)['anatpoints'][:, 2], (5, 0, 2))


if __name__ == '__main__':
    for name, fun in list(globals().items()):
        if name.startswith('test_'):
            fun()
            print(f"{name}: ok")
