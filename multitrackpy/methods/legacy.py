"""Method 'legacy': tracking as it was done with the MATLAB tool multitrack (MTT files), reimplemented in Python.

The old workflow had two steps, both are reproduced here:

1. "Python detection v1" (detection_type 1; multitrackpy up to 1.2, imported with multitrack.import.pytracking):
   Per frame and independent of other frames, pixels above a brightness threshold are grouped into blobs, blobs are
   triangulated between cameras, and the triangulated points are matched to the model LEDs by their mutual distances.
   A frame is accepted if the four best matching LEDs are all closer than 0.1 to their triangulated points.

2. MATLAB tracking (multitrack.detect.detectframe; detection_type 0 forward, 2 reverse): Starting from the pose of a
   solved frame at most 5 frames away, the six pose parameters are optimized with fminsearch (Nelder-Mead), such that
   the projected LEDs fall on bright pixels in all cameras. The cost is the value of an "error image" at the projected
   LED positions: brightness below 250 in a small disc, only where the image is more than 50 brighter than the median
   frame of the video, 1000 elsewhere. The fit first uses a blurred error image, then the sharp one. A pose is
   rejected if the mean error of the second best camera is above 650. Frames that step 1 solved are not touched.
   First all frames are done in forward direction, then the frames that are still unsolved in reverse direction.

Also the following properties of the MATLAB code are kept (option one_based_pixels): Projected pixel coordinates are
computed as OpenCV would (first pixel at 0), but are used as MATLAB indices (first pixel at 1) when the error image
is read. Poses of step 2 are therefore fitted to an image that is shifted by one pixel in x and y.

Differences to the original: The Euler angle representation of step 1 poses is chosen per work package (same
rotation). Blobs of step 1 may be found in another order. Frames whose camera image cannot be read are skipped for
that camera. If more than led_maxpixels pixels are above the threshold, the camera is not used in step 1.
"""
import logging

import numpy as np
from scipy import ndimage, optimize

from multitrackpy import detection, options, parallel
from multitrackpy.methods.base import TrackingMethod
from multitrackpy.progress import Progress
from multitrackpy.results import STATUS_FAILED, STATUS_OK, TrackingResult
from multitrackpy.v1 import pointcloud

logger = logging.getLogger(__name__)

TYPE_FORWARD, TYPE_PYTHON, TYPE_REVERSE = 0, 1, 2
MAXPIXERROR = 200.0
EDGEWEIGHT = 0.1


def get_default_legacy_opts():
    return {
        # Step 1: python detection v1
        'pydetect': True,  # Run step 1 (False: only frames after initial_poses can be tracked)
        'led_thres': 150,  # Min brightness of LED pixels
        'led_maxpixels': 5000,  # Max number of pixels above threshold
        'linedist_thres': 0.2,  # Max distance between two camera rays of the same LED (calibration units)
        'corr_thres': 0.1,  # Max difference of point distances between model and triangulation (calibration units)
        'import_error_thres': 0.1,  # The four best LEDs have to be closer than this to their points (calibr. units)
        # Step 2: MATLAB tracking
        'matlab': True,  # Run step 2
        'reverse': True,  # Also run step 2 in reverse direction on unsolved frames
        'gsvthresh': 250.0,  # Brightness of an LED ("gsv" in the multitrack window)
        'medoffset': 50.0,  # Pixels have to be brighter than the median frame by this
        'median_frames': 200,  # Number of frames, spread over the video, the median frame is made from
        'ledsize_in_pixels': 1.0,  # Radius of the disc that the error image is averaged over
        'gfiltsd': 2.0,  # Sigma of the blurred error image (px)
        'tolx': 1e-3, 'tolfun': 1e-1, 'maxfunevals': 10000, 'maxiter': 1000,  # fminsearch
        'maxloops_filtered': 10, 'maxloops_raw': 10,  # Max restarts of fminsearch on blurred / sharp error image
        'min_relative_improvement': 1e-4,  # Restart fminsearch while the cost improves by more than this
        'max_reference_dist': 5,  # Max distance to the solved frame that the fit starts from (frames)
        'error_2ndcam_discard_thres': 650.0,  # Reject if the mean error of the second best camera is above
        'min_cam_n': 2,  # Min number of cameras
        'one_based_pixels': True,  # Read the error image as MATLAB did (see module documentation)
        'chunk_size': 500,  # Frames per work package
    }


# ---------------------------------------------------------------------------------------------------------------------
# Euler angles of the MATLAB tool (pitchrollyaw2rotmat_dg): ea = (pitch, roll, yaw), X_world = R @ x_model + T
# ---------------------------------------------------------------------------------------------------------------------
def ea_to_matrix(ea):
    pitch, roll, yaw = ea
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    B = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    C = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    D = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    return D @ C @ B


def matrix_to_ea(A):
    """The two Euler angle solutions of a rotation matrix, (2, 3) with rows (pitch, roll, yaw)."""
    out = np.zeros((2, 3))
    theta = np.arcsin(np.clip(A[2, 0], -1, 1))
    for i, th in enumerate((theta, np.pi - theta)):
        c = np.cos(th)
        out[i] = (th, np.arctan2(-A[2, 1] / c, A[2, 2] / c), np.arctan2(-A[1, 0] / c, A[0, 0] / c))
    return out


def eas_to_matrices(ea):
    R = np.full((len(ea), 3, 3), np.nan)
    for i in np.flatnonzero(np.all(np.isfinite(ea), axis=1)):
        R[i] = ea_to_matrix(ea[i])
    return R


def matrices_to_eas(R):
    """Euler angles for a sequence of rotations: of the two solutions, the one closer to the frame before (as
    multitrack.import.pytracking)."""
    ea = np.full((len(R), 3), np.nan)
    prev = np.zeros(3)
    for i in np.flatnonzero(np.all(np.isfinite(R), axis=(1, 2))):
        a = matrix_to_ea(R[i])
        ea[i] = prev = a[np.argmin(np.sum(np.abs(a - prev), axis=1))]
    return ea


# ---------------------------------------------------------------------------------------------------------------------
# Error image (calc_im_e, and the blurred version of detectframe)
# ---------------------------------------------------------------------------------------------------------------------
def _disc_kernel(r):
    c = int(np.ceil(r))
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    d = np.sqrt(xx ** 2 + yy ** 2)
    w = 1 - (1 - EDGEWEIGHT) * d / r
    w = np.where(d <= r, w, 0.0)
    return w / w.max(), int(np.count_nonzero(d <= r))


def _gauss_weights(sd):
    n = int(np.ceil(sd * 10))
    x = np.arange(n) - (n - 1) / 2
    g = np.exp(-x ** 2 / (2 * sd ** 2))
    return g / g.sum()


def conv_same_1d(a, g, axis):
    """conv2(a, g, 'same') of MATLAB along one axis (zero padded; kernels of even length are off center)."""
    n = len(g)
    c = int(np.ceil((n - 1) / 2))
    return ndimage.correlate1d(a, g[::-1], axis=axis, mode='constant', cval=0.0, origin=n - 1 - n // 2 - c)


def error_region(img, med, o, kernel):
    """Part of the error image that differs from the background value.

    Returns (n_active, (y0, x0, values) or None): number of pixels brighter than the median frame + offset, and the
    error values in the bounding box of the candidate pixels (background value where not a candidate).
    """
    w, n_template = kernel
    background = n_template * MAXPIXERROR
    H, W = img.shape
    mask = img > med + o['medoffset']
    n_active = int(np.count_nonzero(mask))
    test = mask & (img >= o['gsvthresh'] - MAXPIXERROR)
    ys, xs = np.nonzero(test)
    if len(ys) == 0:
        return n_active, None
    y0, y1, x0, x1 = max(ys.min() - 1, 0), min(ys.max() + 2, H), max(xs.min() - 1, 0), min(xs.max() + 2, W)
    cand = ndimage.binary_dilation(test[y0:y1, x0:x1], structure=np.ones((3, 3), dtype=bool))
    # Not closer than one LED radius to the image border
    r = o['ledsize_in_pixels']
    yy, xx = np.arange(y0, y1) + 1, np.arange(x0, x1) + 1  # MATLAB indices
    cand &= ((yy >= r + 1) & (yy <= H - r))[:, None] & ((xx >= r + 1) & (xx <= W - r))[None, :]
    c = w.shape[0] // 2
    ya, yb, xa, xb = max(y0 - c, 0), min(y1 + c, H), max(x0 - c, 0), min(x1 + c, W)
    clipped = np.clip(o['gsvthresh'] - img[ya:yb, xa:xb].astype(float), 0, MAXPIXERROR)
    e = ndimage.correlate(clipped, w, mode='constant')[y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return n_active, (int(y0), int(x0), np.where(cand, e, background).astype(np.float32))


class ErrorImages:
    """Sharp and blurred error image of one camera frame."""

    def __init__(self, shape, n_active, region, background, gauss, border):
        self.n_active = n_active
        self.shape = shape
        self.raw = np.full(shape, background)
        self.filtered = background * border  # blurred constant background, zero padded as conv2 does
        if region is not None:
            y0, x0, values = region
            h, w = values.shape
            self.raw[y0:y0 + h, x0:x0 + w] = values
            pad = len(gauss)
            d = np.zeros((h + 2 * pad, w + 2 * pad))
            d[pad:pad + h, pad:pad + w] = values - background
            d = conv_same_1d(conv_same_1d(d, gauss, 0), gauss, 1)
            ya, yb, xa, xb = max(y0 - pad, 0), min(y0 + h + pad, shape[0]), max(x0 - pad, 0), min(x0 + w + pad,
                                                                                               shape[1])
            self.filtered[ya:yb, xa:xb] += d[ya - y0 + pad:yb - y0 + pad, xa - x0 + pad:xb - x0 + pad]


def sample(im, ab, one_based):
    """Bilinear interpolation of an error image at pixel coordinates ab (n, 2), as quickefunc.

    Returns (inside (n,) bool, values of the points that are inside).
    """
    H, W = im.shape
    x, y = ab[:, 0], ab[:, 1]
    with np.errstate(invalid='ignore'):
        if one_based:
            m = (x >= 1) & (x < W) & (y >= 1) & (y < H)
        else:
            m = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    x, y = x[m], y[m]
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    c, r = xi.astype(np.intp) - int(one_based), yi.astype(np.intp) - int(one_based)
    v = (1 - fx) * ((1 - fy) * im[r, c] + fy * im[r + 1, c]) + fx * ((1 - fy) * im[r, c + 1] + fy * im[r + 1, c + 1])
    return m, v


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame work
# ---------------------------------------------------------------------------------------------------------------------
class LegacyEngine:
    def __init__(self, videos, rig, model_points, framemap, medframes, opts):
        self.videos, self.rig, self.framemap, self.medframes, self.o = videos, rig, framemap, medframes, opts
        self.model = np.asarray(model_points, dtype=float)
        self.n_cams, self.n_leds = rig.n_cams, self.model.shape[0]
        self.readers = None
        self.kernel = _disc_kernel(opts['ledsize_in_pixels'])
        self.background = self.kernel[1] * MAXPIXERROR
        self.gauss = _gauss_weights(opts['gfiltsd'])
        self._border = {}
        # Projection as cameralib.transform.space2image with distortion model0 (1 + k1 r^2 + k2 r^4)
        cams = [cam['camera'] for cam in rig.camerasystem.cameras]
        self.A = np.array([np.asarray(c.A, dtype=float)[:2, :2] for c in cams])
        self.c0 = np.array([np.asarray(c.A, dtype=float)[:2, 2] for c in cams]) - rig.offsets
        self.k = np.array([np.asarray(c.k, dtype=float)[:2] for c in cams])
        if any(np.any(np.asarray(c.k, dtype=float)[2:] != 0) for c in cams):
            logger.warning("Legacy mode uses only the radial distortion coefficients k1 and k2, as MATLAB did.")

    # -- images
    def read(self, fridx):
        """Images of all cameras for a fridx (closest camera frame), None for cameras without a frame."""
        if self.readers is None:
            logging.getLogger('svidreader').setLevel(logging.ERROR)
            self.readers = [detection.open_reader(v) for v in self.videos]
        imgs = []
        for i_cam in range(self.n_cams):
            fr = self.framemap.nearest_frame(fridx, i_cam)
            img = None
            if fr >= 0:
                try:
                    img = np.asarray(self.readers[i_cam].get_data(fr))
                    img = img if img.ndim == 2 else img[..., 0]
                except Exception as e:  # noqa - an unreadable frame is a missing frame
                    logger.warning(f"Cam {i_cam}, frame {fr}: read error ({e})")
            imgs.append(img)
        return imgs

    def error_regions(self, imgs):
        return [None if img is None else error_region(img, self.medframes[i], self.o, self.kernel)
                for i, img in enumerate(imgs)]

    def error_images(self, regions):
        out = []
        for i_cam, reg in enumerate(regions):
            if reg is None:
                out.append(None)
                continue
            shape = self.medframes[i_cam].shape
            if shape not in self._border:
                self._border[shape] = np.outer(conv_same_1d(np.ones(shape[0]), self.gauss, 0),
                                               conv_same_1d(np.ones(shape[1]), self.gauss, 0))
            out.append(ErrorImages(shape, reg[0], reg[1], self.background, self.gauss, self._border[shape]))
        return out

    # -- step 1
    def pydetect(self, imgs):
        """Python detection v1. Returns (R, T, error3d (n_leds,)) or None."""
        o = self.o
        minima = []
        for img in imgs:
            xy = np.zeros((0, 2))
            if img is not None:
                m = img >= o['led_thres']
                n = np.count_nonzero(m)
                if 0 < n <= o['led_maxpixels']:
                    lab, k = ndimage.label(m, structure=np.ones((3, 3)))
                    com = ndimage.center_of_mass(img.astype(float), lab, np.arange(1, k + 1))
                    xy = np.asarray(com, dtype=float).reshape(-1, 2)[:, ::-1]
            minima.append(xy)
        if sum(len(m) > 0 for m in minima) < 2:
            return None
        try:
            # The triangulation of multitrackpy 1.x, with the blobs of one camera as the points to find. It is
            # method 'main_camera' of triangulate_unsorted; calibcamlib before that method has it under its
            # former name (same code, same result).
            cs = self.rig.camerasystem
            if hasattr(cs, 'triangulate_unsorted'):
                points = cs.triangulate_unsorted(minima, self.rig.offsets, o['linedist_thres'],
                                                 method='main_camera', max_main_points=30)
            else:
                points = cs.triangulate_nopointcorr(minima, self.rig.offsets, o['linedist_thres'], max_points=30)
        except Exception as e:  # noqa
            logger.debug(f"Triangulation failed: {e}")
            return None
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return None
        R, t, errors = pointcloud.find_trafo_nocorr(self.model, points, o['corr_thres'], False)
        best = np.sort(errors)[:min(4, len(errors))]  # NaN (unmatched LEDs) sort last
        if np.any(np.isnan(R)) or not np.all(best < o['import_error_thres']):
            return None
        return R, np.asarray(t).ravel(), errors

    # -- step 2
    def project(self, X):
        """World points (n, 3) -> pixel coordinates in the videos (n_cams, n, 2), numerically as MATLAB."""
        Xc = np.einsum('cij,nj->cni', self.rig.R, X) + self.rig.t[:, None, :]
        ab = Xc[..., :2] / Xc[..., 2:3]
        s2 = np.sum(ab ** 2, axis=-1, keepdims=True)
        ab = ab * (1 + self.k[:, None, 0:1] * s2 + self.k[:, None, 1:2] * s2 ** 2)
        return np.einsum('cij,cnj->cni', self.A, ab) + self.c0[:, None, :]

    def cost(self, p, ims, ulist, full=False):
        """quickefunc: mean error image value at the projected LEDs, over the cameras in ulist."""
        ab = self.project(self.model @ ea_to_matrix(p[3:6]).T + p[0:3])
        total, count = 0.0, 0
        emat = np.full((len(ulist), self.n_leds), np.nan) if full else None
        for i, c in enumerate(ulist):
            m, v = sample(ims[c], ab[c], self.o['one_based_pixels'])
            total += v.sum()
            count += len(v)
            if full:
                emat[i, m] = v
        e = total / count if count else np.inf
        return (e, emat) if full else e

    def fit(self, T_prev, ea_prev, images):
        """Pose from the pose of a neighboring frame (detectframe). Returns (T, ea, mean error) or None."""
        o = self.o
        R_prev = ea_to_matrix(ea_prev)
        reproj = self.project(self.model @ R_prev.T + T_prev)
        ulist = []
        for c, im in enumerate(images):
            if im is None or im.n_active == 0:
                continue
            H, W = im.shape
            with np.errstate(invalid='ignore'):
                visible = np.all(reproj[c] >= 1, axis=1) & (reproj[c][:, 0] < W) & (reproj[c][:, 1] < H)
            if np.any(visible):
                ulist.append(c)
        if len(ulist) < o['min_cam_n']:
            return None

        p0_1 = np.concatenate((T_prev, ea_prev))
        p0_2 = p0_1.copy()
        p0_2[0:3] += R_prev @ (self.model[0] - self.model[1])
        nm = {'xatol': o['tolx'], 'fatol': o['tolfun'], 'maxfev': int(o['maxfunevals']), 'maxiter': int(o['maxiter'])}

        filtered = [None if im is None else im.filtered for im in images]
        raw = [None if im is None else im.raw for im in images]
        # Start: best point on the line through the previous pose along the first strut (blurred error image)
        tt = np.arange(-10, 11) / 10
        etest = [self.cost(p0_1 + t * (p0_2 - p0_1), filtered, ulist) for t in tt]
        best = int(np.argmin(etest))
        val, bestp = etest[best], p0_1 + tt[best] * (p0_2 - p0_1)

        for ims, maxloops in ((filtered, o['maxloops_filtered']), (raw, o['maxloops_raw'])):
            prev, n_loops = np.inf, 0
            while 1 - val / prev > o['min_relative_improvement'] and n_loops < maxloops:
                n_loops += 1
                prev = val
                res = optimize.minimize(self.cost, bestp, args=(ims, ulist), method='Nelder-Mead', options=nm)
                bestp, val = res.x, res.fun

        _, err = self.cost(bestp, raw, ulist, full=True)
        if not np.all(np.isfinite(bestp)):
            return None
        # Mean over LEDs per camera (NaN if an LED is outside of the image, sorted last, as in MATLAB)
        sortedmerr = np.sort(err.mean(axis=1))
        if err.size > 1 and sortedmerr[1] > o['error_2ndcam_discard_thres']:
            return None
        return bestp[0:3], bestp[3:6], float(np.nanmean(err)) if np.any(np.isfinite(err)) else np.nan


# ---------------------------------------------------------------------------------------------------------------------
# Passes over frames
# ---------------------------------------------------------------------------------------------------------------------
def _new_state(n):
    return {'T': np.full((n, 3), np.nan), 'ea': np.full((n, 3), np.nan), 'type': np.full(n, np.nan),
            'error': np.full(n, np.nan), 'error3d': np.full(n, np.nan), 'n_cams': np.zeros(n, dtype=np.int8),
            'hopeless': np.zeros(n, dtype=bool)}  # hopeless: too few cameras with bright pixels for step 2


def _neighbor(state, fridxs, pos, max_dist, reverse, usable=None):
    """Position of the solved frame that the fit of frame `pos` starts from (find_neighbor), or None."""
    step = 1 if reverse else -1
    q = pos + step
    while 0 <= q < len(fridxs) and abs(int(fridxs[q]) - int(fridxs[pos])) <= max_dist:
        if not np.isnan(state['type'][q]) and (usable is None or usable[q]):
            return q
        q += step
    return None


def _try_fit(engine, state, pos, q, images, det_type):
    res = engine.fit(state['T'][q], state['ea'][q], images)
    if res is None:
        return False
    state['T'][pos], state['ea'][pos], state['error'][pos] = res
    state['type'][pos] = det_type
    return True


def _make_worker(engine_args, init):
    return LegacyEngine(*engine_args), init


def _process_chunk(worker, fridxs):
    """Step 1 and forward pass of step 2 for a run of frames, and the reverse pass as far as it is final."""
    engine, init = worker
    o = engine.o
    n = len(fridxs)
    state = _new_state(n)
    if init is not None:
        idx, known = init.lookup(fridxs)
        state['T'][known], state['type'][known] = init.t[idx[known]], TYPE_PYTHON
        state['ea'][known] = matrices_to_eas(init.R[idx[known]])

    cache = {}
    preea = np.zeros(3)
    for pos, f in enumerate(fridxs):
        if not np.isnan(state['type'][pos]):
            continue
        imgs = engine.read(int(f))
        state['n_cams'][pos] = sum(img is not None for img in imgs)
        if o['pydetect']:
            res = engine.pydetect(imgs)
            if res is not None:
                R, T, errors = res
                ea = matrix_to_ea(R)
                state['ea'][pos] = preea = ea[np.argmin(np.sum(np.abs(ea - preea), axis=1))]
                state['T'][pos], state['type'][pos] = T, TYPE_PYTHON
                state['error3d'][pos] = np.nanmax(errors)
                continue
        if not o['matlab']:
            continue
        regions = engine.error_regions(imgs)
        if sum(r is not None and r[0] > 0 for r in regions) < o['min_cam_n']:
            state['hopeless'][pos] = True
            continue
        q = _neighbor(state, fridxs, pos, o['max_reference_dist'], reverse=False)
        if q is None or not _try_fit(engine, state, pos, q, engine.error_images(regions), TYPE_FORWARD):
            if o['reverse']:
                cache[pos] = regions

    # Frames before the first solved frame may still be solved in forward direction from the frames before this
    # run. All others are final here, so the reverse pass can be done for them.
    solved = np.flatnonzero(~np.isnan(state['type']))
    first_solved = int(solved[0]) if len(solved) else n
    reverse_tried = np.zeros(n, dtype=bool)
    for pos in sorted(cache.keys(), reverse=True):
        if pos < first_solved:
            break
        q = _neighbor(state, fridxs, pos, o['max_reference_dist'], reverse=True)
        if q is not None:
            reverse_tried[pos] = True
            _try_fit(engine, state, pos, q, engine.error_images(cache[pos]), TYPE_REVERSE)
    state['first_solved'] = first_solved
    state['reverse_tried'] = reverse_tried
    return state


def _stitch(engine, state, fridxs, chunk, lead, reverse_tried):
    """Completes the passes across the borders of the work packages, so that the result does not depend on them."""
    o = engine.o
    n = len(fridxs)
    max_dist = o['max_reference_dist']

    def images(pos):
        imgs = engine.read(int(fridxs[pos]))
        state['n_cams'][pos] = sum(img is not None for img in imgs)
        regions = engine.error_regions(imgs)
        if sum(r is not None and r[0] > 0 for r in regions) < o['min_cam_n']:
            return None
        return engine.error_images(regions)

    # Forward: frames at the start of a work package that had no solved frame before them within the package
    n_fwd = 0
    forward_ok = state['type'] != TYPE_REVERSE  # the forward pass comes before the reverse pass
    for pos in np.flatnonzero(lead & ~state['hopeless']):
        if not np.isnan(state['type'][pos]):
            continue
        q = _neighbor(state, fridxs, pos, max_dist, reverse=False, usable=forward_ok)
        if q is None:
            continue
        ims = images(pos)
        if ims is not None and _try_fit(engine, state, pos, q, ims, TYPE_FORWARD):
            n_fwd += 1
            forward_ok[pos] = True

    # Reverse: unsolved frames that were not tried against the neighbor they have now
    n_rev = 0
    new = np.zeros(n, dtype=bool)
    if o['reverse']:
        for pos in range(n - 1, -1, -1):
            if not np.isnan(state['type'][pos]) or state['hopeless'][pos]:
                continue
            q = _neighbor(state, fridxs, pos, max_dist, reverse=True)
            if q is None or (reverse_tried[pos] and chunk[q] == chunk[pos] and not new[q]):
                continue
            ims = images(pos)
            if ims is not None and _try_fit(engine, state, pos, q, ims, TYPE_REVERSE):
                n_rev += 1
                new[pos] = True
    return n_fwd, n_rev


def median_frames(videos, n_frames, n_sample=200, progress=True):
    """Median frame of each video, from n_sample frames spread over the video (as multitrack add_vid)."""
    out = []
    with Progress(len(videos), "Legacy mode: median frames", progress, unit='cameras') as bar:
        for i_cam, video in enumerate(videos):
            reader = detection.open_reader(video)
            step = max(1, int(round((n_frames[i_cam] - 1) / n_sample)))
            frames = []
            for fr in range(0, n_frames[i_cam], step):
                img = np.asarray(reader.get_data(fr))
                frames.append(img if img.ndim == 2 else img[..., 0])
            reader.close()
            # MATLAB keeps the integer type of the video, rounding half values up
            out.append(np.floor(np.median(np.stack(frames), axis=0) + 0.5).astype(np.float32))
            bar.update(1)
    return out


def cached_median_frames(videos, n_frames, n_sample, cache_file=None, progress=True):
    """median_frames, kept in cache_file (npz) if one is given: reading the frames takes a while."""
    if cache_file is not None and cache_file.is_file():
        with np.load(cache_file) as f:
            if int(f['n_sample']) == n_sample and list(f['n_frames']) == [int(n) for n in n_frames]:
                return [f[f'cam{i}'] for i in range(len(videos))]
    medframes = median_frames(videos, n_frames, n_sample, progress)
    if cache_file is not None:
        np.savez_compressed(cache_file, n_sample=n_sample, n_frames=np.asarray(n_frames),
                            **{f'cam{i}': m for i, m in enumerate(medframes)})
    return medframes


def track(videos, rig, model, framemap, fridxs=None, legacy_opts=None, medframes=None, init=None, n_cpu=1,
          progress=True, meta=None):
    """Tracks with the legacy method. Returns a results.TrackingResult.

    medframes: median frame per camera (default: computed from the videos).
    init: optional results.KnownPoses (e.g. manually set poses). They are kept as they are and serve as starting
        points, like frames of detection type 1.
    """
    o = options.merge(get_default_legacy_opts(), legacy_opts, name='legacy options')
    fridxs = np.arange(framemap.n_frames) if fridxs is None else np.asarray(fridxs, dtype=np.int64)
    if np.any(np.diff(fridxs) <= 0):
        raise ValueError("Frame indices have to be increasing")
    n = len(fridxs)
    if medframes is None:
        n_frames = [int(framemap.frame0[:, c].max()) + 1 for c in range(rig.n_cams)]
        medframes = median_frames(videos, n_frames, o['median_frames'], progress)

    engine_args = (videos, rig, model.space_coords, framemap, medframes, o)
    chunks = [fridxs[i:i + o['chunk_size']] for i in range(0, n, o['chunk_size'])]
    parts = []
    with Progress(n, "Legacy tracking", progress) as bar:
        for part in parallel.imap(_process_chunk, chunks, n_cpu, context=(_make_worker, (engine_args, init))):
            parts.append(part)
            bar.update(len(part['type']))

    state = {key: np.concatenate([p[key] for p in parts]) for key in _new_state(0)}
    chunk = np.concatenate([np.full(len(p['type']), i) for i, p in enumerate(parts)])
    lead = np.concatenate([np.arange(len(p['type'])) < p['first_solved'] if i > 0 else
                           np.zeros(len(p['type']), dtype=bool) for i, p in enumerate(parts)])
    reverse_tried = np.concatenate([p['reverse_tried'] for p in parts])
    if o['matlab']:
        n_fwd, n_rev = _stitch(LegacyEngine(*engine_args), state, fridxs, chunk, lead, reverse_tried)
        logger.info(f"Legacy mode: {n_fwd} forward and {n_rev} reverse frames solved across work packages")

    solved = ~np.isnan(state['type'])
    full_meta = {'method': 'legacy', 'legacy_opts': o}
    full_meta.update(meta or {})
    return TrackingResult(
        fridx=fridxs, R=eas_to_matrices(state['ea']), t=state['T'],
        status=np.where(solved, STATUS_OK, STATUS_FAILED).astype(np.int8),
        flags=np.zeros(n, dtype=np.uint8),
        quality={'detection_type': state['type'].astype(np.float32),
                 'legacy_error': state['error'].astype(np.float32),
                 'legacy_error3d': state['error3d'].astype(np.float32)},
        match=None, n_cams=state['n_cams'], model=model,
        times=None if framemap.times is None else framemap.times[fridxs], meta=full_meta)


class LegacyMethod(TrackingMethod):
    name = 'legacy'
    description = "As the MATLAB tool multitrack: python detection v1, then image fit from neighboring frames"
    uses_blobs = False
    option_groups = {'legacy_opts': get_default_legacy_opts}

    def track(self, recording, model, fridxs, opts=None, n_cpu=1, progress=True, meta=None, init=None):
        o = options.merge(get_default_legacy_opts(), (opts or {}).get('legacy_opts'), name='legacy options')
        cache = None
        if recording.cache_dir is not None:
            cache = recording.cache_dir / f"{recording.name}_legacy_medframes.npz"
        medframes = cached_median_frames(recording.videos, recording.n_frames, o['median_frames'], cache, progress)
        return track(recording.videos, recording.rig, model, recording.framemap, fridxs, o, medframes=medframes,
                     init=init, n_cpu=n_cpu, progress=progress, meta=meta)

    def summary(self, result):
        types = result.quality['detection_type']
        return ["Detection types - " + ", ".join(f"{name}: {int(np.count_nonzero(types == k))}" for k, name in
                                                 ((TYPE_PYTHON, 'python v1'), (TYPE_FORWARD, 'forward'),
                                                  (TYPE_REVERSE, 'reverse')))]
