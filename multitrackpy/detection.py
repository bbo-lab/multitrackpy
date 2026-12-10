"""LED blob detection in single camera frames, and the on-disk store of detections.

Detection is deliberately independent of everything else: it only turns each frame of each camera into a short list
of blobs. All later stages (object model, pose) work on this list, so they can be re-run without touching the videos.
"""
import logging
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

from multitrackpy.progress import Progress

logger = logging.getLogger(__name__)

# Columns of a blob row
X, Y, AREA, SUM, PEAK, N_COMP = range(6)
BLOB_COLUMNS = ('x', 'y', 'area', 'sum', 'peak', 'n_in_component')

# Frame status
STATUS_MISSING = -1  # not processed
STATUS_OK = 0
STATUS_OVEREXPOSED = 1  # too many bright pixels (e.g. room light on)
STATUS_READ_ERROR = 2


def get_default_detection_opts():
    return {
        'peak_thres': 80,  # Min raw brightness of the peak of a blob (image brightness units)
        'contrast_thres': 30,  # Min brightness above local background of pixels belonging to a blob
        'peak_contrast_thres': 45,  # Min brightness above local background of the peak of a blob
        'smooth_sigma': 1.0,  # Gaussian smoothing before peak detection (px)
        'background_sigma': 8.0,  # Scale of the local background (glow on fur and implant) that is removed (px)
        'peak_distance': 2,  # Peaks closer than this are one peak (px)
        'min_area': 4,  # Min number of pixels of a blob
        'led_maxpixels': 20000,  # More pixels above peak_thres than this: frame is not usable (e.g. room light)
        'max_blobs': 24,  # Keep at most this many (brightest) blobs per frame
    }


def detect_blobs(img, opts=None):
    """Detects LED blobs in a single frame.

    LEDs that are close in the image merge into one connected bright region. Regions are therefore split at the
    watershed between brightness peaks, where peaks can be told apart. Where they cannot, the blob is reported once
    (its area tells that it might contain several LEDs); pose estimation handles that.

    Returns (blobs, status). blobs is (n, 6) float32 with columns BLOB_COLUMNS; x/y are 0-based pixel coordinates
    (x: column, y: row, integer at pixel centers).
    """
    if opts is None:
        opts = get_default_detection_opts()
    img = np.squeeze(np.asarray(img))
    if img.ndim == 3:
        img = img[..., 0]

    empty = np.zeros((0, len(BLOB_COLUMNS)), dtype=np.float32)

    bright = img >= opts['peak_thres']
    rows = np.flatnonzero(bright.any(axis=1))
    if len(rows) == 0:
        return empty, STATUS_OK
    cols = np.flatnonzero(bright.any(axis=0))
    bright = bright[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if int(np.count_nonzero(bright)) > opts['led_maxpixels']:
        return empty, STATUS_OVEREXPOSED

    blobs = []
    # Work on the regions around bright pixels only, frames are almost entirely dark
    pad = int(np.ceil(2 * max(opts['background_sigma'], opts['smooth_sigma']))) + 2
    coarse, _ = ndimage.label(ndimage.binary_dilation(bright, iterations=pad))
    for sl in ndimage.find_objects(coarse):
        r0 = max(rows[0] + sl[0].start - pad, 0)
        r1 = min(rows[0] + sl[0].stop + pad, img.shape[0])
        c0 = max(cols[0] + sl[1].start - pad, 0)
        c1 = min(cols[0] + sl[1].stop + pad, img.shape[1])
        blobs.extend(_detect_blobs_roi(img[r0:r1, c0:c1].astype(np.float32), opts, r0, c0))

    if len(blobs) == 0:
        return empty, STATUS_OK
    blobs = np.asarray(blobs, dtype=np.float32)
    if blobs.shape[0] > opts['max_blobs']:
        blobs = blobs[np.argsort(-blobs[:, SUM])[:opts['max_blobs']]]
    return blobs, STATUS_OK


def _detect_blobs_roi(roi, opts, r0, c0):
    smooth = ndimage.gaussian_filter(roi, opts['smooth_sigma']) if opts['smooth_sigma'] > 0 else roi
    if opts['background_sigma'] > 0:
        contrast = smooth - ndimage.gaussian_filter(roi, opts['background_sigma'])
    else:
        contrast = smooth
    mask = contrast >= opts['contrast_thres']
    comp, n_comp = ndimage.label(mask, structure=np.ones((3, 3)))
    if n_comp == 0:
        return []

    # Peaks: plateaus of local maxima (saturated LEDs have flat tops)
    size = 2 * int(opts['peak_distance']) + 1
    peak_mask = (mask & (smooth == ndimage.maximum_filter(smooth, size=size)) & (smooth >= opts['peak_thres'])
                 & (contrast >= opts['peak_contrast_thres']))
    peak_lbl, n_peaks = ndimage.label(peak_mask, structure=np.ones((3, 3)))
    if n_peaks == 0:
        return []
    idx = np.arange(1, n_peaks + 1)
    peak_pos = np.asarray(ndimage.center_of_mass(peak_mask, peak_lbl, idx)).reshape(-1, 2)
    peak_val = np.asarray(ndimage.maximum(smooth, peak_lbl, idx)).reshape(-1)
    # Component of each peak (looked up by label, a plateau centroid may fall outside its plateau for odd shapes)
    peak_comp = np.asarray(ndimage.maximum(comp, peak_lbl, idx)).astype(int).reshape(-1)

    blobs = []
    rr, cc = np.nonzero(mask)
    comp_of_px = comp[rr, cc]
    for i_comp in np.unique(peak_comp):
        px = comp_of_px == i_comp
        pr, pc = rr[px], cc[px]
        w = np.maximum(contrast[pr, pc], 0)
        peaks = np.flatnonzero(peak_comp == i_comp)
        if len(peaks) == 1:
            owner = np.zeros(len(pr), dtype=int)
        else:  # Split the component between its peaks (nearest peak)
            d2 = (pr[:, None] - peak_pos[peaks, 0][None]) ** 2 + (pc[:, None] - peak_pos[peaks, 1][None]) ** 2
            owner = np.argmin(d2, axis=1)
        for k, i_peak in enumerate(peaks):
            sel = owner == k
            area = int(np.count_nonzero(sel))
            if area < opts['min_area']:
                continue
            ws = w[sel]
            s = float(ws.sum())
            blobs.append((c0 + float((pc[sel] * ws).sum()) / s, r0 + float((pr[sel] * ws).sum()) / s,
                          area, s, float(peak_val[i_peak]), len(peaks)))
    return blobs


# ---------------------------------------------------------------------------------------------------------------------
# Running over videos
# ---------------------------------------------------------------------------------------------------------------------
def open_reader(video):
    import svidreader
    return svidreader.get_reader(str(video), backend="iio", cache=False)


def _detect_range(args):
    video, i_cam, frames, opts = args
    logging.getLogger('svidreader').setLevel(logging.ERROR)
    reader = open_reader(video)
    blobs, counts, status = [], np.zeros(len(frames), dtype=np.int64), np.zeros(len(frames), dtype=np.int8)
    for i, fr in enumerate(frames):
        try:
            img = reader.get_data(int(fr))
        except Exception as e:  # noqa - any read problem makes this frame a failed frame, not the run
            logger.warning(f"Cam {i_cam}, frame {fr}: read error ({e})")
            status[i] = STATUS_READ_ERROR
            continue
        b, status[i] = detect_blobs(img, opts)
        counts[i] = b.shape[0]
        if b.shape[0]:
            blobs.append(b)
    reader.close()
    blobs = np.concatenate(blobs) if blobs else np.zeros((0, len(BLOB_COLUMNS)), dtype=np.float32)
    return i_cam, frames, blobs, counts, status


def _pixels_to_virtual(args):
    rig, i_cam, xy = args
    return rig.pixels_to_virtual(i_cam, xy)


class Detections:
    """Blobs of all cameras, indexed by the frame index of the respective camera video (0-based)."""

    def __init__(self, n_frames, sensor_offsets=None, opts=None):
        self.n_cams = len(n_frames)
        self.n_frames = [int(n) for n in n_frames]
        self.sensor_offsets = np.zeros((self.n_cams, 2)) if sensor_offsets is None else np.asarray(sensor_offsets)
        self.opts = get_default_detection_opts() if opts is None else dict(opts)
        self._frame_blobs = [dict() for _ in range(self.n_cams)]  # frame -> blobs, while collecting
        self.status = [np.full(n, STATUS_MISSING, dtype=np.int8) for n in self.n_frames]
        self._blobs = None  # After finalize: per cam (M, 6)
        self._start = None  # After finalize: per cam (n_frames + 1)
        self._uv = None  # After set_rig: per cam (M, 2) virtual pixels
        self._uv_rig = None  # The rig that _uv was computed for

    # -- building
    def add(self, i_cam, frames, blobs, counts, status):
        starts = np.concatenate(([0], np.cumsum(counts)))
        for i, fr in enumerate(frames):
            self._frame_blobs[i_cam][int(fr)] = blobs[starts[i]:starts[i + 1]]
        self.status[i_cam][np.asarray(frames, dtype=int)] = status
        self._blobs = None
        self._uv = None

    def _finalize(self):
        if self._blobs is not None:
            return
        self._blobs, self._start = [], []
        for i_cam in range(self.n_cams):
            counts = np.zeros(self.n_frames[i_cam], dtype=np.int64)
            frames = np.array(sorted(self._frame_blobs[i_cam].keys()), dtype=int)
            if len(frames):
                counts[frames] = [self._frame_blobs[i_cam][fr].shape[0] for fr in frames]
                blobs = np.concatenate([self._frame_blobs[i_cam][fr] for fr in frames])
            else:
                blobs = np.zeros((0, len(BLOB_COLUMNS)), dtype=np.float32)
            self._blobs.append(blobs)
            self._start.append(np.concatenate(([0], np.cumsum(counts))))

    # -- access
    def set_rig(self, rig, n_cpu=1, progress=False):
        """Computes the undistorted virtual pixel coordinates of all blobs (see cameras.py).

        Removing the distortion takes a few us per blob, which is minutes for a long recording: it is done once
        per rig (further calls with the same rig do nothing), and on n_cpu cores.
        """
        self._finalize()
        if self._uv is not None and self._uv_rig is rig:
            return
        chunk = 100000
        tasks = [(rig, i_cam, self._blobs[i_cam][i:i + chunk, (X, Y)].astype(float))
                 for i_cam in range(self.n_cams) for i in range(0, len(self._blobs[i_cam]), chunk)]
        parts = [[] for _ in range(self.n_cams)]
        with Progress(sum(len(t[2]) for t in tasks), "Undistorting LED positions", progress, unit='blobs') as bar:
            if n_cpu > 1 and len(tasks) > 1:
                with Pool(n_cpu) as pool:
                    for (_, i_cam, xy), uv in zip(tasks, pool.imap(_pixels_to_virtual, tasks)):
                        parts[i_cam].append(uv)
                        bar.update(len(xy))
            else:
                for task in tasks:
                    parts[task[1]].append(_pixels_to_virtual(task))
                    bar.update(len(task[2]))
        self._uv = [np.concatenate(p) if p else np.zeros((0, 2)) for p in parts]
        self._uv_rig = rig

    def get(self, i_cam, frame):
        """Blobs of camera i_cam at its frame index `frame`: (blobs (n, 6), virtual pixels (n, 2)).

        None if that frame is not usable (not processed, overexposed, read error, out of range).
        """
        if frame < 0 or frame >= self.n_frames[i_cam] or self.status[i_cam][frame] != STATUS_OK:
            return None
        if self._blobs is None or self._uv is None:
            raise RuntimeError("Detections.set_rig() has to be called before blobs are accessed")
        sl = slice(self._start[i_cam][frame], self._start[i_cam][frame + 1])
        return self._blobs[i_cam][sl], self._uv[i_cam][sl]

    def processed_frames(self, i_cam):
        return np.flatnonzero(self.status[i_cam] != STATUS_MISSING)

    # -- io
    def save(self, filename):
        self._finalize()
        with h5py.File(filename, 'w') as f:
            f.attrs['format'] = 'multitrackpy-detections'
            f.attrs['version'] = 1
            f.attrs['blob_columns'] = list(BLOB_COLUMNS)
            f.attrs['sensor_offsets'] = self.sensor_offsets
            for key, value in self.opts.items():
                f.attrs[f'opts.{key}'] = value
            for i_cam in range(self.n_cams):
                g = f.create_group(f'cam{i_cam}')
                g.create_dataset('blobs', data=self._blobs[i_cam], compression='gzip', shuffle=True)
                g.create_dataset('start', data=self._start[i_cam], compression='gzip', shuffle=True)
                g.create_dataset('status', data=self.status[i_cam], compression='gzip')

    @staticmethod
    def load(filename):
        with h5py.File(filename, 'r') as f:
            if f.attrs.get('format') != 'multitrackpy-detections':
                raise ValueError(f"{filename} is not a multitrackpy detections file")
            n_cams = len([k for k in f.keys() if k.startswith('cam')])
            opts = {k[5:]: v.item() if hasattr(v, 'item') else v for k, v in f.attrs.items() if k.startswith('opts.')}
            status = [np.asarray(f[f'cam{i}/status']) for i in range(n_cams)]
            det = Detections([len(s) for s in status], np.asarray(f.attrs['sensor_offsets']), opts)
            det.status = status
            det._blobs = [np.asarray(f[f'cam{i}/blobs']) for i in range(n_cams)]
            det._start = [np.asarray(f[f'cam{i}/start']) for i in range(n_cams)]
        return det

    def merge_missing_from(self, other):
        """Takes over all frames from `other` that are not processed here."""
        self._unpack()
        other._finalize()
        for i_cam in range(self.n_cams):
            take = np.flatnonzero((self.status[i_cam] == STATUS_MISSING) & (other.status[i_cam] != STATUS_MISSING))
            for fr in take:
                self._frame_blobs[i_cam][int(fr)] = other._blobs[i_cam][other._start[i_cam][fr]:
                                                                        other._start[i_cam][fr + 1]]
            self.status[i_cam][take] = other.status[i_cam][take]
        self._blobs = None
        self._uv = None

    def _unpack(self):
        if self._blobs is None:
            return
        for i_cam in range(self.n_cams):
            if len(self._frame_blobs[i_cam]):
                continue
            for fr in np.flatnonzero(self.status[i_cam] != STATUS_MISSING):
                self._frame_blobs[i_cam][int(fr)] = self._blobs[i_cam][self._start[i_cam][fr]:
                                                                       self._start[i_cam][fr + 1]]


def read_video_info(videos):
    """Returns (n_frames, sensor_offsets, fps) of the videos.

    sensor_offsets: (n_cams, 2) position (x, y) of the first stored pixel on the full sensor. Calibrations refer to
    the full sensor, while videos may hold a cropped region of it. The offset is taken from the metadata that
    svidreader provides (for ccv files: sensor.offset of the file header); videos without this entry are taken as
    not cropped.
    """
    n_frames, offsets, fps = [], [], []
    for video in videos:
        reader = open_reader(video)
        meta = reader.get_meta_data()
        n_frames.append(len(reader))
        offsets.append(sensor_offset_from_meta(meta, video))
        fps.append(meta.get('fps'))
        reader.close()
    return n_frames, np.asarray(offsets, dtype=float), fps


def sensor_offset_from_meta(meta, video=''):
    sensor = meta.get('sensor') if hasattr(meta, 'get') else None
    offset = sensor.get('offset') if hasattr(sensor, 'get') else None
    if offset is None:
        logger.warning(f"{video}: no sensor offset in the video metadata, assuming an uncropped video (0, 0). "
                       f"Give the offsets explicitly if the video is cropped.")
        return [0.0, 0.0]
    offset = [float(v) for v in np.asarray(offset).ravel()]
    if len(offset) != 2 or not np.all(np.isfinite(offset)):
        raise ValueError(f"{video}: unexpected sensor offset in the video metadata: {offset}")
    return offset


def detect_videos(videos, cam_frames=None, opts=None, n_cpu=1, chunk_size=500, detections=None, progress=True):
    """Detects blobs in the given frames of each video.

    cam_frames: per camera, an iterable of frame indices of that video (None: all frames).
    detections: existing Detections to add to (frames that are already processed are skipped).
    """
    if opts is None:
        opts = get_default_detection_opts()
    logging.getLogger('svidreader').setLevel(logging.ERROR)
    if detections is None:
        n_frames, offsets, _ = read_video_info(videos)
        detections = Detections(n_frames, offsets, opts)
    else:
        detections._unpack()

    tasks = []
    for i_cam, video in enumerate(videos):
        frames = np.arange(detections.n_frames[i_cam]) if cam_frames is None else np.unique(cam_frames[i_cam])
        frames = frames[(frames >= 0) & (frames < detections.n_frames[i_cam])]
        frames = frames[detections.status[i_cam][frames] == STATUS_MISSING]
        for i in range(0, len(frames), chunk_size):
            tasks.append((str(video), i_cam, frames[i:i + chunk_size], opts))
    if not tasks:
        return detections
    # Go through the videos side by side, so that the workers spread over the files instead of all reading one
    tasks.sort(key=lambda t: (int(t[2][0]), t[1]))

    with Progress(sum(len(t[2]) for t in tasks), "Detecting LEDs", progress, unit='camera frames') as bar:
        if n_cpu > 1:
            with Pool(n_cpu) as pool:
                for res in pool.imap_unordered(_detect_range, tasks):
                    detections.add(*res)
                    bar.update(len(res[1]))
        else:
            for task in tasks:
                res = _detect_range(task)
                detections.add(*res)
                bar.update(len(res[1]))
    return detections
