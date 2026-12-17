"""Correcting the poses of an open result (corrections.py)."""
from functools import partial

import numpy as np

from multitrackpy import corrections as corr, naming, results
from multitrackpy.geometry import rms
from multitrackpy.session.history import CORRECTED


class Correcting:
    """Part of a session.Session. Attributes:

    corrections   frame index -> corrections.Correction; marks that do not suffice for a pose (yet) are in here, too
    solver        pose.PoseSolver with the options of the result
    source        corrections.FrameBlobs, None without detections or if the files with frame times are missing
    """

    def __init__(self, session):
        self.session, self.corrections = session, {}
        file = corr.corrections_file(session.prefix)
        try:
            self.corrections = corr.load(file)
        except Exception as e:
            session.notes.append(f"{file.name} could not be read: {e}")
        self._tracked = {}  # frame index -> its row of the result before it was corrected in this session
        self.solver = corr.solver_of(session.result, session.rig)
        self.source = None if session.detections is None or not session.framemap.has_videos() else corr.FrameBlobs(
            session.detections, session.rig, session.framemap)

    def all(self):
        """Everything here that belongs to the LEDs and poses of the result: (corrections, those before, solver)."""
        return self.corrections, self._tracked, self.solver

    def replace(self, corrections, tracked, solver):
        """After the result was replaced: as all() returned it, or new."""
        self.corrections, self._tracked, self.solver = corrections, tracked, solver

    # -----------------------------------------------------------------------------------------------------------------
    def set_led_mark(self, fridx, i_cam, led, xy):
        """Marks where a camera sees an LED at a frame. The pose is solved as soon as the marks suffice: see
        correction_problem()."""
        if led not in self.session.result.model.led_names:
            raise ValueError(f"There is no LED '{led}'")
        old = self.corrections.get(fridx)
        new = old.copy() if old is not None and old.action == corr.LED else corr.Correction(corr.LED)
        new.marks[(i_cam, led)] = (float(xy[0]), float(xy[1]))
        self._correct(fridx, new)

    def remove_led_mark(self, fridx, i_cam, led):
        old = self.corrections.get(fridx)
        if old is None or (i_cam, led) not in old.marks:
            return
        new = old.copy()
        del new.marks[(i_cam, led)]
        self._correct(fridx, new if new.marks else None)

    def choose_candidate(self, fridx, k):
        """Takes one of the candidate poses of an ambiguous frame. Raises ValueError if it does not hold."""
        R, t, _, _ = self.candidates(fridx)[k]
        self._correct(fridx, corr.Correction(corr.POSE, R=R.copy(), t=t.copy()))

    def reject(self, fridx):
        """The frame has no pose."""
        self._correct(fridx, corr.Correction(corr.REJECT))

    def remove_correction(self, fridx):
        """Takes the correction of a frame back; it gets the pose that tracking gives it. Raises ValueError if that is
        not known: for a correction of an earlier session, without detections."""
        if fridx in self.corrections:
            self._correct(fridx, None)

    def _correct(self, fridx, correction):
        result, i = self.session.result, self.session.index(fridx)
        if i is None:
            raise ValueError("This frame was not tracked")
        before, old = self._state(fridx, [i]), self.corrections.get(fridx)
        applied = self._suffices(old)
        if self._suffices(correction):
            corr.apply_frame(result, fridx, correction, self.solver, self.source)  # ValueError: nothing changed
            if not applied:
                self._tracked[fridx] = before[2][i]
        elif applied:  # no longer corrected (or too few marks are left): back to what tracking gave
            tracked = self._tracked.pop(fridx, None)
            if tracked is not None:
                self._restore({i: tracked})
            elif self.source is not None:
                corr.track_again(result, fridx, self.solver, self.source)
            elif correction is None or old.action == corr.LED:
                raise ValueError("This correction was made in an earlier session. Without it, the frame has to be "
                                 "tracked again, which needs the detections (and the frame times, if there are files "
                                 "with them)")
            else:  # LEDs are marked now in place of a chosen or rejected pose: none until the marks suffice
                corr.set_frame(result, i, None, results.STATUS_FAILED)
                corr.update_jumps(result, [i])
        self.corrections.pop(fridx, None)
        if correction is not None:
            self.corrections[fridx] = correction
        self._remember(fridx, before)
        self.session.poses_changed()

    def _suffices(self, correction):
        """Whether a correction (None: none) gives the pose of its frame."""
        return correction is not None and self._problem(correction) is None

    def _problem(self, correction):
        return corr.marks_problem(correction.marks, self.session.result.model) if correction.action == corr.LED else None

    def track_around(self, fridx, max_frames, cancelled=lambda: False):
        """Follows the pose of a frame into the frames around it: the changes for set_poses(). Changes nothing
        itself, so it can run in another thread while nothing else is corrected."""
        if self.source is None:
            raise ValueError("Tracking needs the detections, which were not found" if self.session.detections is None else
                             "Tracking needs the frame times, which were not found")
        return corr.track_around(self.session.result, fridx, self.solver, self.source, max_frames, self.corrections,
                                 cancelled=cancelled)

    def set_poses(self, fridx, changes):
        """Takes over the changes of track_around() from a frame."""
        if changes:
            before = self._state(fridx, list(changes))
            corr.set_poses(self.session.result, changes)
            self._remember(fridx, before)
            self.session.poses_changed()

    # -----------------------------------------------------------------------------------------------------------------
    # Undo
    def _remember(self, fridx, before):
        self.session.history.add(CORRECTED, before, partial(self._state, fridx, list(before[2])),
                                 partial(self._set_state, fridx))

    def _state(self, fridx, positions):
        """(correction of a frame, its row before it was corrected, rows of the result at these positions)"""
        return self.corrections.get(fridx), self._tracked.get(fridx), {i: self._row(i) for i in positions}

    def _set_state(self, fridx, correction, tracked, rows):
        for values, old in ((self.corrections, correction), (self._tracked, tracked)):
            values.pop(fridx, None)
            if old is not None:
                values[fridx] = old
        self._restore(rows)
        self.session.poses_changed()

    def _row(self, i):
        """Everything that a correction changes at a position of the result."""
        r = self.session.result
        k = r.candidates_row(i)
        return (r.R[i].copy(), r.t[i].copy(), r.status[i], {name: v[i] for name, v in r.quality.items()},
                None if r.match is None else r.match[i].copy(), None if k is None else (k, r.candidates.selected[k]))

    def _restore(self, rows):
        r = self.session.result
        for i, (R, t, status, quality, match, selected) in rows.items():
            r.R[i], r.t[i], r.status[i] = R, t, status
            for name, value in quality.items():
                r.quality[name][i] = value
            if match is not None:
                r.match[i] = match
            if selected is not None:
                r.candidates.selected[selected[0]] = selected[1]
        corr.update_jumps(r, sorted(rows))

    # -----------------------------------------------------------------------------------------------------------------
    # What is shown of it
    def candidates(self, fridx):
        """The candidate poses of an ambiguous frame: [(R, t, score, whether it is the pose of the frame)]."""
        c, k = self.session.result.candidates, self.session.result.candidates_row(self.session.index(fridx))
        if k is None:
            return []
        return [(c.R[k, j], c.t[k, j], float(c.score[k, j]), j == c.selected[k]) for j in range(c.t.shape[1])
                if np.isfinite(c.t[k, j, 0])]

    def correction_problem(self, fridx):
        """Why the marks of a frame do not give a pose, as text; None if they do or if there are none."""
        c = self.corrections.get(fridx)
        return None if c is None else self._problem(c)

    def correction_text(self, fridx):
        c = self.corrections.get(fridx)
        if c is None:
            return "not corrected"
        if c.action == corr.LED:
            problem = self._problem(c)
            return f"{len(c.marks)} LED views marked" + ('' if problem is None else f", not enough: {problem}")
        return "rejected: no pose" if c.action == corr.REJECT else "pose chosen among the candidates"

    def led_marks(self, fridx, i_cam):
        """Marked LEDs in the view of a camera at a frame: [(LED name, (x, y))]."""
        c = self.corrections.get(fridx)
        return [] if c is None else [(led, xy) for (cam, led), xy in c.marks.items() if cam == i_cam]

    def led_mark_at(self, fridx, i_cam, xy, max_distance):
        """The marked LED closest to a pixel position, None if there is none within max_distance."""
        near = [(np.hypot(p[0] - xy[0], p[1] - xy[1]), led) for led, p in self.led_marks(fridx, i_cam)]
        return min(near)[1] if near and min(near)[0] <= max_distance else None

    def led_table(self, fridx):
        """Per LED: (name, cameras it is marked in, rms distance of the marks from the pose in pixels)."""
        result, i, c = self.session.result, self.session.index(fridx), self.corrections.get(fridx)
        marks = {} if c is None else c.marks
        projected = None
        if i is not None and marks and np.isfinite(result.t[i, 0]):
            projected = self.session.rig.project_pixels(result.model.space_coords @ result.R[i].T + result.t[i])
        rows = []
        for k, led in enumerate(result.model.led_names):
            cams = sorted(cam for cam, name in marks if name == led)
            rows.append((led, cams, np.nan if projected is None else rms(
                [np.linalg.norm(projected[cam, k] - marks[(cam, led)]) for cam in cams])))
        return rows

    def snap(self, fridx, i_cam, xy, max_distance):
        """The centre of the blob closest to a pixel position, or the position itself if there is none within
        max_distance."""
        blobs = self.session.blobs(fridx, i_cam)
        if blobs is None or len(blobs) == 0:
            return tuple(xy)
        distance = np.linalg.norm(blobs - np.asarray(xy, dtype=float), axis=1)
        best = int(np.argmin(distance))
        return tuple(float(v) for v in blobs[best]) if distance[best] <= max_distance else tuple(xy)

    # -----------------------------------------------------------------------------------------------------------------
    def save(self):
        """Writes the corrections and the poses, if poses were changed. Returns the files written."""
        session, written = self.session, []
        if CORRECTED not in session.modified:
            return written
        # An empty file takes the place of one with corrections; after tracking with other LEDs, it needs none
        if (self.corrections or naming.LEDS not in session.modified
                or corr.corrections_file(session.prefix).is_file()):
            written.append(corr.save_next_to(session.prefix, self.corrections, session.result))
        session.result.save(session.tracking_file)
        return written + [session.tracking_file]
