"""Pose of the LED object model in a single frame.

Convention: X_world = R @ x_model + t, in calibration units and in the world frame of the calibration.

The pose is found by explaining the detected blobs of all cameras with the projected model, not by triangulating
individual LEDs first. This is what makes merged LEDs harmless: several LEDs may project into the same blob, and such
a blob then constrains their common center instead of a single LED.

Per frame:
 1. Hypotheses: blobs are triangulated without knowing which LED they are; triples of the resulting points that are
    consistent with the distances of a triple of model LEDs give pose hypotheses. A pose predicted from the previous
    frame is an additional hypothesis.
 2. The best hypotheses are refined on the 2d blobs of all cameras and scored by how many LED views they explain.
 3. If a clearly different pose explains the frame about as well as the best one, the frame is ambiguous. All
    candidates are returned, the decision is taken later from unambiguous neighbors (see tracker).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Match kinds per (cam, led)
MATCH_NONE, MATCH_SINGLE, MATCH_MERGED = 0, 1, 2


def get_default_pose_opts():
    return {
        'gate': 3.0,  # Max distance between a projected LED and its blob center (px)
        'gate_wide': 8.0,  # Same, in the first refinement iterations of a new hypothesis (px)
        'merge_slack': 1.5,  # LEDs sharing a blob have to project within blob radius + this (px)
        'merge_credit': 0.5,  # Score of an LED view in a shared blob, relative to an LED with its own blob
        'linedist_thres': 0.15,  # Max distance of two camera rays that may see the same LED (calibration units)
        'cluster_dist': 0.2,  # Triangulated candidates closer than this are the same point (calibration units)
        'corr_thres': 0.15,  # Max difference of point distances between model and triangulation (calibration units)
        'max_points': 20,  # Max number of triangulated points used for hypotheses
        'max_hypotheses': 3000,  # Max number of triple hypotheses evaluated per frame
        'n_refine': 6,  # Number of best hypotheses that are refined in 2d
        'min_leds': 4,  # Min number of different LEDs matched for a valid pose
        'min_leds_multi': 3,  # Min number of LEDs matched in at least two cameras for a valid pose
        'min_obs': 7,  # Min number of matched LED views (LED x camera) for a valid pose
        'min_score': 12.0,  # Min score for a valid pose (about: number of well fitting LED views). Guards against
        # poses that are made up from a few reflections when the LEDs are not visible.
        'max_rms': 2.0,  # Max rms reprojection error for a valid pose (px)
        'ambiguity_ratio': 0.85,  # A different pose with at least this fraction of the best score makes a frame ambiguous
        'same_pose_dist': 0.3,  # Poses whose LEDs all differ by less than this are the same (calibration units)
        'ambiguity_dist': 1.0,  # Poses with an LED differing by more than this are alternatives (calibration units)
        'max_alternatives': 3,  # Number of candidate poses kept for an ambiguous frame
    }


# ---------------------------------------------------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------------------------------------------------
def rotvec_to_matrix(w):
    theta = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + np.sin(theta) / theta * K + (1 - np.cos(theta)) / theta ** 2 * (K @ K)


def kabsch(A, B):
    """Rigid transforms mapping point sets A (..., n, 3) onto B (..., n, 3): B ~ A @ R.T + t."""
    ca, cb = A.mean(axis=-2, keepdims=True), B.mean(axis=-2, keepdims=True)
    H = np.swapaxes(A - ca, -1, -2) @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(H.shape)
    D[..., 0, 0] = 1
    D[..., 1, 1] = 1
    D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    t = cb[..., 0, :] - np.einsum('...ij,...j->...i', R, ca[..., 0, :])
    return R, t


def pairwise_dist(A, B=None):
    B = A if B is None else B
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)


def triple_hypotheses(points, model, tol, noncollinear, max_hypotheses):
    """Rigid transforms from all triples of `points` whose distances match a (non-collinear) triple of model points.

    Returns R (H, 3, 3), t (H, 3).
    """
    K, L = points.shape[0], model.shape[0]
    if K < 3:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    Dp, Dm = pairwise_dist(points), pairwise_dist(model)
    # Consistency of two assignments (point p -> led a) and (point q -> led b)
    cons = np.abs(Dp[:, None, :, None] - Dm[None, :, None, :]) < tol
    cons &= ~np.eye(K, dtype=bool)[:, None, :, None]
    cons &= ~np.eye(L, dtype=bool)[None, :, None, :]
    M = cons.reshape(K * L, K * L)
    e1, e2 = np.nonzero(np.triu(M, 1))
    if len(e1) == 0:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    common = M[e1] & M[e2]
    ie, n3 = np.nonzero(common)
    keep = n3 > e2[ie]
    n1, n2, n3 = e1[ie[keep]], e2[ie[keep]], n3[keep]
    a, b, c = n1 % L, n2 % L, n3 % L
    keep = noncollinear[a, b, c]
    n1, n2, n3, a, b, c = n1[keep], n2[keep], n3[keep], a[keep], b[keep], c[keep]
    if len(n1) == 0:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    if len(n1) > max_hypotheses:  # deterministic thinning
        sel = np.linspace(0, len(n1) - 1, max_hypotheses).astype(int)
        n1, n2, n3, a, b, c = n1[sel], n2[sel], n3[sel], a[sel], b[sel], c[sel]
    A = model[np.stack((a, b, c), axis=1)]
    B = points[np.stack((n1 // L, n2 // L, n3 // L), axis=1)]
    return kabsch(A, B)


def noncollinear_triples(model, min_height=0.3):
    """(L, L, L) bool: triangle of the three model points is not degenerate (smallest height > min_height)."""
    v1 = model[None, :, None, :] - model[:, None, None, :]
    v2 = model[None, None, :, :] - model[:, None, None, :]
    area2 = np.linalg.norm(np.cross(v1, v2), axis=-1)
    D = pairwise_dist(model)
    longest = np.maximum(np.maximum(D[:, :, None], D[:, None, :]), D[None, :, :])
    with np.errstate(divide='ignore', invalid='ignore'):
        height = np.where(longest > 0, area2 / longest, 0)
    return height > min_height


def register_points(points, model, tol, noncollinear=None, max_hypotheses=3000):
    """Registers unlabeled 3d points to the model. Returns (R, t, assignment, n_inliers).

    assignment: (L,) index into points for each model point, -1 if it has no point within tol.
    """
    if noncollinear is None:
        noncollinear = noncollinear_triples(model)
    R, t = triple_hypotheses(points, model, tol, noncollinear, max_hypotheses)
    if R.shape[0] == 0:
        return None, None, np.full(model.shape[0], -1), 0
    Xh = np.einsum('hij,lj->hli', R, model) + t[:, None, :]
    D = np.linalg.norm(Xh[:, :, None, :] - points[None, None, :, :], axis=-1)
    dmin = D.min(axis=2)
    inl = dmin < tol
    n_inl = inl.sum(axis=1)
    err = np.where(inl, dmin, 0).sum(axis=1)
    best = np.lexsort((err, -n_inl))[0]
    assignment = np.where(inl[best], D[best].argmin(axis=1), -1)
    # A point can only be one LED
    used, cnt = np.unique(assignment[assignment >= 0], return_counts=True)
    for p in used[cnt > 1]:
        leds = np.flatnonzero(assignment == p)
        assignment[leds[np.argsort(D[best][leds, p])[1:]]] = -1
    m = assignment >= 0
    if m.sum() >= 3:
        Rb, tb = kabsch(model[m], points[assignment[m]])
    else:
        Rb, tb = R[best], t[best]
    return Rb, tb, assignment, int(m.sum())


# ---------------------------------------------------------------------------------------------------------------------
# Observations of one frame
# ---------------------------------------------------------------------------------------------------------------------
class FrameObservations:
    """Blobs of all cameras in one frame, in virtual pixels (see cameras.py)."""

    def __init__(self, rig, uv_list, radius_list):
        """uv_list / radius_list: per camera (n, 2) / (n,) arrays, or None for a camera without usable frame."""
        self.n_cams = rig.n_cams
        self.n = np.array([0 if uv is None else len(uv) for uv in uv_list])
        self.cam_valid = np.array([uv is not None for uv in uv_list])
        n_max = max(int(self.n.max()), 1)
        self.uv = np.full((self.n_cams, n_max, 2), np.nan)
        self.rad = np.zeros((self.n_cams, n_max))
        self.rays = []
        for i_cam in range(self.n_cams):
            if self.n[i_cam] > 0:
                self.uv[i_cam, :self.n[i_cam]] = uv_list[i_cam]
                self.rad[i_cam, :self.n[i_cam]] = radius_list[i_cam]
                self.rays.append(rig.virtual_to_rays(i_cam, uv_list[i_cam]))
            else:
                self.rays.append(np.zeros((0, 3)))


@dataclass
class PoseCandidate:
    R: np.ndarray
    t: np.ndarray
    score: float = 0.0
    n_obs: int = 0  # matched LED views (LED x camera)
    n_single: int = 0  # ... of which the LED has a blob of its own
    n_leds: int = 0  # different LEDs matched
    n_leds_multi: int = 0  # LEDs matched in at least two cameras
    rms: float = np.nan  # rms reprojection error (px)
    n_unexplained: int = 0  # blobs close to the object that no LED explains
    match: np.ndarray = None  # (n_cams, n_leds) MATCH_*
    valid: bool = False


@dataclass
class FrameResult:
    candidates: list = field(default_factory=list)  # Sorted by score, best first; only valid poses
    ambiguous: bool = False

    @property
    def best(self):
        return self.candidates[0] if self.candidates else None


# ---------------------------------------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------------------------------------
class PoseSolver:
    def __init__(self, rig, model, opts=None):
        self.rig = rig
        self.model = np.asarray(model, dtype=float)
        self.n_leds = self.model.shape[0]
        self.opts = get_default_pose_opts()
        if opts is not None:
            self.opts.update(opts)
        self.noncollinear = noncollinear_triples(self.model)
        self.model_radius = float(np.linalg.norm(self.model - self.model.mean(axis=0), axis=1).max())

    def make_observations(self, uv_list, radius_list):
        return FrameObservations(self.rig, uv_list, radius_list)

    # -- matching projected LEDs to blobs
    def _match(self, R, t, obs, gate):
        """Assigns projected LEDs to blobs.

        Returns P (C, L, 2), z (C, L) and the groups as arrays over group members:
        (member cam, member led, member group id), and per group: (cam, blob, size).
        A group is one blob together with all LEDs that it explains (size 1: a normal, separate LED).
        """
        o = self.opts
        Xw = self.model @ R.T + t
        P, z = self.rig.project_virtual(Xw)
        with np.errstate(invalid='ignore'):
            D = np.linalg.norm(P[:, :, None, :] - obs.uv[:, None, :, :], axis=-1)
        D[~np.isfinite(D)] = np.inf
        D[z <= 0] = np.inf
        nb = D.argmin(axis=2)
        d = np.take_along_axis(D, nb[:, :, None], axis=2)[:, :, 0]
        rad = np.take_along_axis(obs.rad, nb, axis=1) + o['merge_slack']

        m_cam, m_led, m_grp, g_cam, g_blob, g_size = [], [], [], [], [], []
        claim = d <= np.maximum(gate, rad)
        for c in np.flatnonzero(claim.any(axis=1)):
            leds = np.flatnonzero(claim[c])
            blobs = nb[c, leds]
            for b in np.unique(blobs):
                S = leds[blobs == b]
                if len(S) > 1:
                    inside = S[d[c, S] <= rad[c, S]]
                    if len(inside) >= 2:
                        S = inside
                    else:
                        S = S[[np.argmin(d[c, S])]]
                if len(S) == 1 and d[c, S[0]] > gate:
                    continue
                g = len(g_cam)
                g_cam.append(c)
                g_blob.append(b)
                g_size.append(len(S))
                m_cam.extend([c] * len(S))
                m_led.extend(S.tolist())
                m_grp.extend([g] * len(S))
        groups = (np.asarray(m_cam, dtype=int), np.asarray(m_led, dtype=int), np.asarray(m_grp, dtype=int),
                  np.asarray(g_cam, dtype=int), np.asarray(g_blob, dtype=int), np.asarray(g_size, dtype=int))
        return Xw, P, z, groups

    def _residuals(self, P, obs, groups):
        m_cam, m_led, m_grp, g_cam, g_blob, g_size = groups
        Pg = np.zeros((len(g_cam), 2))
        np.add.at(Pg, m_grp, P[m_cam, m_led])
        Pg /= g_size[:, None]
        return Pg - obs.uv[g_cam, g_blob]

    def _jacobian(self, R, Xw, z, groups):
        """d(group residual) / d(pose), pose perturbation: R <- exp(w) R, t <- t + dt. Shape (G, 2, 6)."""
        m_cam, m_led, m_grp, g_cam, g_blob, g_size = groups
        rig = self.rig
        Xr = Xw[m_led]  # world position of member LEDs
        # d X_world / d w = -[R x]_x = -[X_world - t]_x ; with X_world - t = R x
        Rx = (self.model @ R.T)[m_led]
        dXw = np.zeros((len(m_led), 3, 6))
        dXw[:, 0, 1], dXw[:, 0, 2] = Rx[:, 2], -Rx[:, 1]
        dXw[:, 1, 0], dXw[:, 1, 2] = -Rx[:, 2], Rx[:, 0]
        dXw[:, 2, 0], dXw[:, 2, 1] = Rx[:, 1], -Rx[:, 0]
        dXw[:, 0, 3] = dXw[:, 1, 4] = dXw[:, 2, 5] = 1
        Xc = np.einsum('mij,mj->mi', rig.R[m_cam], Xr) + rig.t[m_cam]
        zc = Xc[:, 2]
        dproj = np.zeros((len(m_led), 2, 3))
        dproj[:, 0, 0] = dproj[:, 1, 1] = rig.f[m_cam] / zc
        dproj[:, 0, 2] = -rig.f[m_cam] * Xc[:, 0] / zc ** 2
        dproj[:, 1, 2] = -rig.f[m_cam] * Xc[:, 1] / zc ** 2
        Jm = dproj @ rig.R[m_cam] @ dXw
        J = np.zeros((len(g_cam), 2, 6))
        np.add.at(J, m_grp, Jm)
        return J / g_size[:, None, None]

    def _weights(self, g_size):
        return np.where(g_size > 1, self.opts['merge_credit'] * g_size, 1.0)

    def refine(self, R, t, obs, wide=True, max_iter=12):
        """Refines a pose on the blobs. Returns (R, t) or None if the pose loses its support."""
        o = self.opts
        n_wide = 3 if wide else 0
        lam = 1e-3
        for it in range(max_iter):
            gate = o['gate_wide'] if it < n_wide else o['gate']
            Xw, P, z, groups = self._match(R, t, obs, gate)
            g_size = groups[5]
            if len(g_size) < 3:
                return None
            r = self._residuals(P, obs, groups)
            J = self._jacobian(R, Xw, z, groups)
            w = self._weights(g_size)
            A = np.einsum('g,gki,gkj->ij', w, J, J)
            g = np.einsum('g,gki,gk->i', w, J, r)
            try:
                delta = -np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-9 * np.eye(6), g)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(delta)):
                return None
            R = rotvec_to_matrix(delta[0:3]) @ R
            t = t + delta[3:6]
            if it >= n_wide and np.abs(delta[0:3]).max() < 1e-5 and np.abs(delta[3:6]).max() < 1e-4:
                break
        # Keep R a rotation matrix after many small updates
        U, _, Vt = np.linalg.svd(R)
        return U @ Vt, t

    def evaluate(self, R, t, obs):
        """Scores a pose on the blobs of all cameras."""
        o = self.opts
        Xw, P, z, groups = self._match(R, t, obs, o['gate'])
        m_cam, m_led, m_grp, g_cam, g_blob, g_size = groups
        cand = PoseCandidate(R=R, t=t, match=np.zeros((self.rig.n_cams, self.n_leds), dtype=np.int8))
        if len(g_cam) == 0:
            return cand
        r = np.linalg.norm(self._residuals(P, obs, groups), axis=1)
        credit = np.clip(1 - (r / o['gate']) ** 2, 0, None) * self._weights(g_size)
        cand.score = float(credit.sum())
        cand.match[m_cam, m_led] = np.where(g_size[m_grp] > 1, MATCH_MERGED, MATCH_SINGLE)
        cand.n_obs = int(len(m_led))
        cand.n_single = int(np.count_nonzero(g_size == 1))
        per_led = (cand.match > 0).sum(axis=0)
        cand.n_leds = int(np.count_nonzero(per_led >= 1))
        cand.n_leds_multi = int(np.count_nonzero(per_led >= 2))
        cand.rms = float(np.sqrt(np.mean(r ** 2)))

        # Blobs near the object that the pose does not explain
        explained = np.zeros(obs.uv.shape[0:2], dtype=bool)
        explained[g_cam, g_blob] = True
        center = np.nanmean(np.where((z > 0)[:, :, None], P, np.nan), axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            reach = self.rig.f * self.model_radius / np.nanmean(np.where(z > 0, z, np.nan), axis=1) + o['gate_wide']
            near = np.linalg.norm(obs.uv - center[:, None, :], axis=-1) < reach[:, None]
        cand.n_unexplained = int(np.count_nonzero(near & ~explained))

        cand.valid = (cand.n_leds >= o['min_leds'] and cand.n_leds_multi >= o['min_leds_multi']
                      and cand.n_obs >= o['min_obs'] and cand.rms <= o['max_rms']
                      and cand.score >= o['min_score'])
        return cand

    # -- hypotheses from scratch
    def triangulate(self, obs):
        """Triangulates blobs without known correspondence. Returns points (K, 3), sorted by number of cameras."""
        o = self.opts
        rig = self.rig
        pts, tags = [], []
        cams = np.flatnonzero(obs.n > 0)
        for ii, i in enumerate(cams):
            for j in cams[ii + 1:]:
                di, dj = obs.rays[i], obs.rays[j]
                w0 = rig.centers[i] - rig.centers[j]
                b = di @ dj.T
                d = di @ w0
                e = dj @ w0
                denom = 1 - b ** 2
                denom[denom < 1e-12] = np.nan
                s = (b * e[None, :] - d[:, None]) / denom
                u = (e[None, :] - b * d[:, None]) / denom
                p1 = rig.centers[i] + s[:, :, None] * di[:, None, :]
                p2 = rig.centers[j] + u[:, :, None] * dj[None, :, :]
                with np.errstate(invalid='ignore'):
                    ok = (np.linalg.norm(p1 - p2, axis=-1) < o['linedist_thres']) & (s > 0) & (u > 0)
                bi, bj = np.nonzero(ok)
                if len(bi):
                    pts.append(0.5 * (p1[bi, bj] + p2[bi, bj]))
                    tags.append(np.stack((np.full(len(bi), i), np.full(len(bi), j)), axis=1))
        if not pts:
            return np.zeros((0, 3))
        pts, tags = np.concatenate(pts), np.concatenate(tags)
        if len(pts) > 1:
            n_comp, lbl = connected_components(csr_matrix(pairwise_dist(pts) < o['cluster_dist']), directed=False)
        else:
            n_comp, lbl = 1, np.zeros(1, dtype=int)
        centers = np.zeros((n_comp, 3))
        np.add.at(centers, lbl, pts)
        centers /= np.bincount(lbl, minlength=n_comp)[:, None]
        cam_seen = np.zeros((n_comp, rig.n_cams), dtype=bool)
        cam_seen[lbl, tags[:, 0]] = True
        cam_seen[lbl, tags[:, 1]] = True
        order = np.argsort(-cam_seen.sum(axis=1), kind='stable')[:o['max_points']]
        return centers[order]

    def search(self, obs):
        """Pose hypotheses from scratch, best first (by agreement with the triangulated points)."""
        o = self.opts
        points = self.triangulate(obs)
        R, t = triple_hypotheses(points, self.model, o['corr_thres'], self.noncollinear, o['max_hypotheses'])
        if R.shape[0] == 0:
            return []
        Xh = np.einsum('hij,lj->hli', R, self.model) + t[:, None, :]
        dmin = np.linalg.norm(Xh[:, :, None, :] - points[None, None, :, :], axis=-1).min(axis=2)
        inl = dmin < o['corr_thres']
        order = np.lexsort((np.where(inl, dmin, 0).sum(axis=1), -inl.sum(axis=1)))
        selected = []
        for h in order:
            if all(np.linalg.norm(Xh[h] - Xh[s], axis=1).max() > o['same_pose_dist'] for s in selected):
                selected.append(h)
                if len(selected) >= o['n_refine']:
                    break
        return [(R[h], t[h]) for h in selected]

    def same_pose(self, c1, c2):
        return self.pose_distance(c1.R, c1.t, c2.R, c2.t) < self.opts['same_pose_dist']

    def pose_distance(self, R1, t1, R2, t2):
        """Largest displacement of a model LED between two poses."""
        return float(np.linalg.norm((self.model @ R1.T + t1) - (self.model @ R2.T + t2), axis=1).max())

    def solve(self, obs, prior=None, search=True):
        """Finds the pose in one frame.

        prior: (R, t) predicted pose, e.g. the pose of the previous frame.
        search: also search from scratch (needed to notice ambiguities; without it only the prior is followed).
        """
        o = self.opts
        result = FrameResult()
        if np.count_nonzero(obs.n > 0) < 2:
            return result

        hypotheses = []
        if prior is not None:
            hypotheses.append((prior[0], prior[1], False))
        if search or prior is None:
            hypotheses.extend((R, t, True) for R, t in self.search(obs))

        candidates = []
        for R, t, wide in hypotheses:
            # A hypothesis next to a pose that is already refined would only converge to it again
            if any(self.pose_distance(R, t, c.R, c.t) < o['same_pose_dist'] for c in candidates):
                continue
            # ... and one that explains far fewer LED views than a known pose cannot compete with it
            if candidates and wide:
                n_wide = len(self._match(R, t, obs, o['gate_wide'])[3][0])
                if n_wide < 0.6 * o['ambiguity_ratio'] * max(c.n_obs for c in candidates):
                    continue
            refined = self.refine(R, t, obs, wide=wide)
            if refined is None and not wide:  # A fast object can leave the tight gate of the prior
                refined = self.refine(R, t, obs, wide=True)
            if refined is None:
                continue
            cand = self.evaluate(refined[0], refined[1], obs)
            if not cand.valid:
                continue
            if any(self.same_pose(cand, c) for c in candidates):
                continue
            candidates.append(cand)
        if not candidates:
            return result

        # Alternatives are clearly different poses; a slightly shifted version of a better pose is none
        candidates.sort(key=lambda c: -c.score)
        distinct = []
        for cand in candidates:
            if all(self.pose_distance(cand.R, cand.t, c.R, c.t) > o['ambiguity_dist'] for c in distinct):
                distinct.append(cand)
        result.candidates = distinct[:o['max_alternatives']]
        result.ambiguous = len(distinct) > 1 and distinct[1].score >= o['ambiguity_ratio'] * distinct[0].score
        return result
