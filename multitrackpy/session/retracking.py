"""Tracking an open result again with the LEDs of another recording (pipeline.replace_model), in a process of its own that
writes into a temporary folder. Its result is taken over like any other change: until save(), in the session only."""
import sys
from pathlib import Path

from multitrackpy import corrections as corr, markedobjects, methods, naming, provenance, results, tracker
from multitrackpy.session.history import CORRECTED, RETRACKED


class Retracking:
    """Part of a session.Session."""

    def __init__(self, session):
        self.session = session
        self._leds_header = None  # of the file with the LEDs, once they were replaced

    def problem(self):
        """Why the recording cannot be tracked again with other LEDs, as text; None if it can."""
        session, name = self.session, self.session.result.meta.get('method', 'new')
        method = methods.available().get(name)
        if method is None or not method.uses_blobs:
            return f"it was tracked with the {name} method, which " + (
                "is not known here" if method is None else "has no detections to reuse")
        if session.detections is None:
            return "the detections were not found"
        if not session.framemap.has_videos():
            return "the frame times were not found"
        if CORRECTED in session.modified:
            return "there are poses that are not saved: save them first"
        for system, tr in session.scene.fixed.items():
            if tr.source == naming.TRACKING_LEDS and session.marking.made_from.get(system) not in session.marking.objects:
                return f"the object that {system} was made from is missing"
        return None

    def command(self, leds_file, folder, n_cpu=1):
        """The command that tracks again with the LEDs in leds_file, and writes into a folder."""
        session = self.session
        return [sys.executable, '-m', 'multitrackpy.replace_model', str(session.tracking_file), str(leds_file),
                '--out', str(Path(folder) / session.prefix.name), '--calibration', str(session.sources.calibration),
                '--detections', str(session.sources.detections_file), '--n_cpu', str(n_cpu)]

    def adopt(self, leds_file, folder):
        """Takes over what command() has written. Objects in tracking_leds follow: those with clicks are solved with
        the new poses, imported positions are converted."""
        session = self.session
        old, prefix = session.result, Path(folder) / session.prefix.name
        new = results.TrackingResult.load(naming.tracking_file(prefix))
        to_new = tracker.compare_models(new.model, old.model)  # x_new = R @ x_old + t
        if not to_new.fits:
            raise ValueError("The LEDs do not fit to those that the recording was tracked with")
        corrections = corr.load(corr.corrections_file(prefix))
        # The files that the result was made from are the same: named as before, not as seen from the folder
        names = ('calibration', 'detections', 'videos', 'time_files', 'time_base_file', 'leds')
        new.meta = {**new.meta, **{k: old.meta[k] for k in names if k in old.meta}}
        corrected = provenance.entries(old.header, 'corrections')
        new.header = {k: v for k, v in (old.header or {}).items() if k not in corrected}
        new.output_opts = old.output_opts
        leds_header = provenance.make_header({'leds_source': leds_file}, relative_to=session.tracking_file.parent,
                                             carry=provenance.entries(old.header, 'calibration', *provenance.RECORDING))
        given = {name: values and markedobjects.move_given(values, to_new.R, to_new.t)
                 for name, values in session.marking.given_on_leds().items()}
        if self._leds_header is None:  # to come back to
            self._leds_header = provenance.read_header(naming.object_file(session.prefix, naming.LEDS))
        session.history.add(RETRACKED, self._state(), self._state, self._set_state)
        self._set_state(new, (corrections, {}, corr.solver_of(new, session.rig)), leds_header, given)

    def _state(self):
        """Everything that depends on the LEDs (as it is, not a copy: what changes it is taken back before)."""
        session = self.session
        return session.result, session.correcting.all(), self._leds_header, session.marking.given_on_leds()

    def _set_state(self, result, correcting, leds_header, given):
        session, self._leds_header = self.session, leds_header
        session.result = session.scene.result = result
        session.scene.set_object(result.model)
        session.correcting.replace(*correcting)
        for name, values in given.items():
            session.marking.objects[name].given = values
        session.modified.add(naming.LEDS)
        session.poses_changed()

    def save(self):
        """Writes the LEDs if they were replaced. Returns the files written."""
        session = self.session
        if naming.LEDS not in session.modified:
            return []
        file = naming.object_file(session.prefix, naming.LEDS)
        session.result.model.save(file, self._leds_header)
        session.result.name_leds(file)
        return [file]
