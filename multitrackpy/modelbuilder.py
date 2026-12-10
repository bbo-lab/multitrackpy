"""Building the object model automatically from the blobs of many frames.

1. Clean blobs (single, seen by several cameras, unambiguous) are triangulated per frame, and the points that move
   rigidly together over the frames give a first, usually incomplete, rigid model (objectmodel.build_rigid_points).
2. With this model, the pose in each frame is solved. Knowing the poses, every blob of every frame is a ray in object
   coordinates, and all light sources that are fixed to the object show up as points where rays of many frames meet -
   also those that are hardly ever seen cleanly in a single frame. This is repeated with the completed set of points.
3. Of these rigid points, the LEDs on the three struts are selected, and brought into canonical coordinates
   (objectmodel.finalize_model).
"""
import logging

import numpy as np
from scipy.spatial import cKDTree

from multitrackpy import objectmodel, options
from multitrackpy.geometry import closest_points_of_rays, cluster_points, lines_meeting_point
from multitrackpy.pose import PoseSolver
from multitrackpy.tracker import solve_frames

logger = logging.getLogger(__name__)


def build_model(source, fridxs=None, model_opts=None, pose_opts=None, unit=None, n_cpu=1):
    """Builds the object model from (a sample of) the frames of an observations.ObservationSource.

    fridxs: frames to use (default: all frames in which at least two cameras have a usable frame); at most
    model_opts['max_frames'] of them, evenly spread, are taken. Returns an objectmodel.ObjectModel.
    """
    o = options.merge(objectmodel.get_default_model_opts(), model_opts, name='model options')
    rig = source.rig
    if fridxs is None:
        fridxs = source.usable_fridxs()
    fridxs = np.asarray(fridxs)
    if len(fridxs) > o['max_frames']:
        fridxs = fridxs[np.linspace(0, len(fridxs) - 1, o['max_frames']).astype(int)]

    if o['triangulation'] not in TRIANGULATIONS:
        raise ValueError(f"Model option triangulation is {o['triangulation']!r}, known: {sorted(TRIANGULATIONS)}")
    triangulate = TRIANGULATIONS[o['triangulation']]
    point_sets = [triangulate(rig, source.blobs(int(fridx)), o['linedist_thres'], o['cluster_dist'],
                              o['min_cams'], o['max_area_ratio']) for fridx in fridxs]
    points, support, spread, n_registered, n_used = objectmodel.build_rigid_points(point_sets, o)
    info = {'fridx_range': [int(fridxs[0]), int(fridxs[-1])], 'n_frames_sampled': int(len(fridxs)),
            'n_frames_clean': int(n_used), 'n_frames_registered': int(n_registered)}

    for i_round in range(o['discover_rounds']):
        sol = solve_frames(source, points, fridxs, pose_opts, {'search_interval': 1}, n_cpu=n_cpu, progress=False)
        good = np.flatnonzero(sol.solved)
        if len(good) < 10:
            logger.warning(f"Object model: only {len(good)} frames could be solved with the first rigid model, "
                           f"the model is not completed from poses.")
            break
        points, support, spread = locate_rigid_points(
            source, fridxs[good], sol.R[good, 0], sol.t[good, 0], points, gate=o['discover_gate'],
            radius=o['discover_radius'], min_fraction=o['discover_min_fraction'], min_dist=o['min_led_dist'])
        info['n_frames_solved'] = int(len(good))
        logger.info(f"Object model: round {i_round}: {len(good)}/{len(fridxs)} frames solved, "
                    f"{len(points)} rigid points, seen in {support.tolist()} frames")
    return objectmodel.finalize_model(points, support, spread, info=info, unit=unit, opts=o)


def triangulate_clean(rig, cam_blobs, linedist_thres=0.1, cluster_dist=0.2, min_cams=3, max_area_ratio=1.7):
    """Triangulates only what is unambiguous: single, normal sized blobs with exactly one partner per camera pair.

    cam_blobs: per camera an observations.CameraBlobs, or None (ObservationSource.blobs).
    linedist_thres: max distance of two camera rays that see the same point. cluster_dist: triangulated candidates
    closer than this are the same point. min_cams: a point has to be seen by this many cameras.
    max_area_ratio: blobs larger than this times the median blob area of their frame may be merged LEDs.
    Returns points (K, 3), re-intersected from all their rays.
    """
    rays = single_blob_rays(rig, cam_blobs, max_area_ratio)
    pts, members = [], []
    cams = [i for i in range(rig.n_cams) if len(rays[i])]
    for ii, i in enumerate(cams):
        for j in cams[ii + 1:]:
            p1, p2, s, u = closest_points_of_rays(rig.centers[i], rays[i], rig.centers[j], rays[j])
            with np.errstate(invalid='ignore'):
                ok = (np.linalg.norm(p1 - p2, axis=-1) < linedist_thres) & (s > 0) & (u > 0)
            # Unambiguous only: one partner in each direction
            ok &= (ok.sum(axis=1, keepdims=True) == 1) & (ok.sum(axis=0, keepdims=True) == 1)
            bi, bj = np.nonzero(ok)
            for a, c in zip(bi, bj):
                pts.append(0.5 * (p1[a, c] + p2[a, c]))
                members.append(((i, a), (j, c)))
    if not pts:
        return np.zeros((0, 3))
    pts = np.asarray(pts)
    n_comp, lbl = cluster_points(pts, cluster_dist)
    out = []
    for k in range(n_comp):
        mem = set(m for idx in np.flatnonzero(lbl == k) for m in members[idx])
        cams_k = [m[0] for m in mem]
        if len(set(cams_k)) != len(cams_k):  # two blobs of the same camera: not clean
            continue
        if len(cams_k) < min(min_cams, len(cams)):
            continue
        X, dist = lines_meeting_point(np.array([rig.centers[m[0]] for m in mem]),
                                      np.array([rays[m[0]][m[1]] for m in mem]))
        if dist.max() < linedist_thres:
            out.append(X)
    return np.asarray(out).reshape(-1, 3)


def single_blob_rays(rig, cam_blobs, max_area_ratio=1.7):
    """Rays (per camera (n, 3)) of the blobs that are single and of normal size, i.e. probably one LED each."""
    rays = []
    for i_cam in range(rig.n_cams):
        blobs = cam_blobs[i_cam]
        if blobs is None or len(blobs) == 0:
            rays.append(np.zeros((0, 3)))
            continue
        ok = (blobs.n_in_component == 1)
        if np.any(ok):
            ok &= blobs.area <= max_area_ratio * np.median(blobs.area[ok])
        rays.append(rig.virtual_to_rays(i_cam, blobs.uv[ok]))
    return rays


def triangulate_unsorted(rig, cam_blobs, linedist_thres=0.1, cluster_dist=0.2, min_cams=3, max_area_ratio=1.7):
    """As triangulate_clean, but with the general method of calibcamlib (helper.triangulate_bundles, behind
    Camerasystem.triangulate_unsorted): ambiguous rays are not dropped; each ray goes to the best supported point
    that claims it.
    """
    try:
        from calibcamlib.helper import triangulate_bundles
    except ImportError as e:
        raise ImportError("Model option triangulation='unsorted' needs a calibcamlib with "
                          "Camerasystem.triangulate_unsorted (branch triangulate-unsorted)") from e
    rays = single_blob_rays(rig, cam_blobs, max_area_ratio)
    n_seeing = sum(len(r) > 0 for r in rays)
    return triangulate_bundles(rig.centers, rays, linedist_thres, cluster_dist, min_cams=min(min_cams, n_seeing))[0]


TRIANGULATIONS = {'clean': triangulate_clean, 'unsorted': triangulate_unsorted}


def locate_rigid_points(source, fridxs, R, t, points, gate=2.5, radius=0.1, min_fraction=0.1, min_dist=0.25):
    """Locates light sources that are fixed to the object, from frames with known pose.

    fridxs (n,), R (n, 3, 3), t (n, 3): frames and their poses. points: (K, 3) known rigid points in object
    coordinates; further ones are discovered.
    gate: max distance of a blob from a projected rigid point to count as its view (px).
    radius: triangulated points within this radius, over frames, form a rigid point.
    min_fraction: a rigid point is seen in at least this fraction of the frames. min_dist: min distance of two points.
    Returns (points, support: number of frames in which each point is seen, spread: rms distance of the rays of its
    views from the point).
    """
    rig = source.rig
    solver = PoseSolver(rig, points)
    n = len(fridxs)
    all_obs, found = [], []
    for i, fridx in enumerate(fridxs):
        obs = source.observations(int(fridx))
        all_obs.append(obs)
        found.append((solver.triangulate(obs) - t[i]) @ R[i])

    # Discover: places in object coordinates where triangulated points of many frames accumulate
    min_count = max(10, min_fraction * n)
    left = np.concatenate(found)
    left = left[np.linalg.norm(left, axis=1) < 10 * max(np.linalg.norm(points, axis=1).max(), 1)]
    points = np.asarray(points, dtype=float)
    while len(left) >= min_count:
        far = cKDTree(points).query(left)[0] > min_dist
        left = left[far]
        if len(left) < min_count:
            break
        tree = cKDTree(left)
        counts = tree.query_ball_point(left, radius, return_length=True)
        i_best = int(np.argmax(counts))
        if counts[i_best] < min_count:
            break
        points = np.vstack((points, np.median(left[tree.query_ball_point(left[i_best], radius)], axis=0)))

    # Locate: each point is where the rays of its views meet. Twice, with a narrowing gate; then statistics only.
    support, spread, rank = None, None, None
    for gate_now, update in ((2 * gate, True), (gate, True), (gate, False)):
        K = len(points)
        A, b = np.zeros((K, 3, 3)), np.zeros((K, 3))
        support, sq_sum, n_views = np.zeros(K, dtype=int), np.zeros(K), np.zeros(K, dtype=int)
        together = np.zeros((K, K), dtype=int)  # views (camera frames) in which two points are both seen
        for i, obs in enumerate(all_obs):
            P, z = rig.project_virtual(points @ R[i].T + t[i])
            with np.errstate(invalid='ignore'):
                D = np.linalg.norm(P[:, :, None, :] - obs.uv[:, None, :, :], axis=-1)
            D[~np.isfinite(D)] = np.inf
            D[z <= 0] = np.inf
            nb = D.argmin(axis=2)
            seen = np.take_along_axis(D, nb[:, :, None], axis=2)[:, :, 0] <= gate_now
            c_idx, k_idx = np.nonzero(seen)
            if len(c_idx) == 0:
                continue
            if rank is not None and len(c_idx) > 1:
                # A blob is the view of one point only: of the best established one that claims it. This removes
                # ghost points, which arise where rays to two different LEDs happen to cross, and own no blob.
                order = np.argsort(rank[k_idx], kind='stable')
                _, first = np.unique((c_idx * D.shape[2] + nb[c_idx, k_idx])[order], return_index=True)
                win = order[first]
                seen = np.zeros_like(seen)
                seen[c_idx[win], k_idx[win]] = True
                c_idx, k_idx = c_idx[win], k_idx[win]
            support += seen.any(axis=0)
            together += seen.T.astype(int) @ seen.astype(int)
            rays = np.array([obs.rays[c][nb[c, k]] for c, k in zip(c_idx, k_idx)]) @ R[i]
            origins = (rig.centers[c_idx] - t[i]) @ R[i]
            Pm = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
            np.add.at(A, k_idx, Pm)
            np.add.at(b, k_idx, np.einsum('nij,nj->ni', Pm, origins))
            np.add.at(sq_sum, k_idx, np.sum(np.einsum('nij,nj->ni', Pm, points[k_idx] - origins) ** 2, axis=1))
            np.add.at(n_views, k_idx, 1)
        spread = np.sqrt(sq_sum / np.maximum(n_views, 1))
        keep = (support >= min_count) & (n_views >= 3)
        if update:
            points = np.array([np.linalg.solve(A[k], b[k]) for k in np.flatnonzero(keep)]).reshape(-1, 3)
            # Two points that ended up in the same place are one
            order = np.argsort(-support[keep], kind='stable')
            chosen = []
            for k in order:
                if all(np.linalg.norm(points[k] - points[c]) > min_dist for c in chosen):
                    chosen.append(k)
            points = points[sorted(chosen)]
            rank = np.argsort(np.argsort(-support[keep][sorted(chosen)], kind='stable'))  # 0: best established
        else:
            keep &= ~merged_led_phantoms(points, n_views, together, 1.5 * radius)
            points, support, spread = points[keep], support[keep], spread[keep]
    return points, support, spread


def merged_led_phantoms(points, n_views, together, max_offset):
    """Finds rigid "points" that are only the common blob of two LEDs that merge in the image.

    Two LEDs that often merge into one blob produce an apparent light source between them. It gives itself away by
    never being seen together with its two LEDs in the same image: where they are separate, it is not there.

    points (K, 3). n_views (K,): number of views of each point. together (K, K): number of views in which two points
    are both seen. max_offset: a phantom is within this distance of the line between its two LEDs.
    Returns (K,) bool.
    """
    K = len(points)
    phantom = np.zeros(K, dtype=bool)
    for m in range(K):
        for a in range(K):
            for b in range(a + 1, K):
                if m == a or m == b or n_views[m] == 0:
                    continue
                ab = points[b] - points[a]
                s = (points[m] - points[a]) @ ab / (ab @ ab)
                if not 0.1 < s < 0.9 or np.linalg.norm(points[m] - points[a] - s * ab) > max_offset:
                    continue
                if together[m, a] < 0.2 * n_views[m] and together[m, b] < 0.2 * n_views[m]:
                    phantom[m] = True
    return phantom
