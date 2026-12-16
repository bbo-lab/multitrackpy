"""What the curves of the head share: which coordinate system stands for it."""
from multitrackpy.naming import ANAT, CAMERA_SYSTEM, TRACKING_LEDS


def head(session, base):
    """(name, transformation into base or None if it does not move there) of anat, or of tracking_leds as long as anat is
    not defined."""
    scene = session.scene
    name = ANAT if scene.transformation(ANAT, CAMERA_SYSTEM) is not None else TRACKING_LEDS
    tr = scene.transformation(name, base)
    return name, tr if tr is not None and tr.dynamic else None
