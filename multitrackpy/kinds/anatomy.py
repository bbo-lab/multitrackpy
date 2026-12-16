"""Eyes and nose: they define anat, the system of the head (x forward, y left, z up, see frames.anatomy_from_eyes_nose)."""
import numpy as np

from multitrackpy import frames
from multitrackpy.kinds import Kind, Option
from multitrackpy.naming import ANAT, TRACKING_LEDS

ORDER = 30


class Anatomy(Kind):
    TEXT = "anatomy: eyes and nose (defines anat)"
    POINTS = ('eye_left', 'eye_right', 'nose')
    LIVES_IN, DEFINES, AXES = TRACKING_LEDS, ANAT, 'flu'
    # By species: what is called forward lies this much above the line from the eyes to the nose
    OPTION = Option("Pitch offset", {'none': 0.0, 'rat': 30.0, 'mouse': 40.0}, ('pitch_offset', 'pitch_offset_deg'),
                    (-90.0, 90.0), '°', "Pitch offset of anat: a positive angle pitches the anatomical axes up, such that "
                                        "forward points above the line from the eyes to the nose")

    def system(self, names, points, rig, number):
        if not np.all(np.isfinite(points[:3])):
            raise ValueError(f"The points {', '.join(self.POINTS)} have to be solved")
        rule = {'method': 'eyes_nose', 'origin': 'eyes_center', 'forward': ['eyes_center', 'nose'],
                'left': ['eye_right', 'eye_left'], 'up': 'orthogonal', 'steps': ['forward', 'left', 'up', 'pitch_offset']}
        return frames.anatomy_from_eyes_nose(*points[:3], np.deg2rad(number)), rule, {}
