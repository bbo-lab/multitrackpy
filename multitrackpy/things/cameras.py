"""The cameras: centres with their viewing direction, and the pyramids that they see."""
import numpy as np

from multitrackpy.naming import CAMERA_SYSTEM
from multitrackpy.things import Item, Thing

ORDER = 50
POSITIONS, FIELDS_OF_VIEW = 'positions', 'fields_of_view'


class Cameras(Thing):
    FAR = True

    def items(self, scene):
        yield Item((self.name, POSITIONS), 'positions', 'Cameras', in_videos=False, shown=('3d',))
        yield Item((self.name, FIELDS_OF_VIEW), 'fields of view', 'Cameras', in_videos=False)

    def still(self, scene, name, base, window):
        return not scene.moves(CAMERA_SYSTEM, base)

    def geometry(self, scene, name, base, fridx, window, fov_distance=None):
        """fov_distance: length of the pyramids (default: a bit further than what was tracked)."""
        R, t = scene.pose(CAMERA_SYSTEM, base, fridx)
        if not np.all(np.isfinite(t[0])):
            return
        rig, centers = scene.rig, scene.rig.centers
        if name == POSITIONS:
            ends = centers + 2 * scene.size() * rig.R[:, 2, :]  # optical axes in camera_system
            segments = np.stack((centers, ends), axis=1)
            yield {'kind': 'points', 'xyz': centers @ R[0].T + t[0], 'labels': [f'cam {i + 1}' for i in range(rig.n_cams)]}
        elif scene.image_sizes is None:
            return
        else:
            distance, segments = 1.2 * scene.camera_distance() if fov_distance is None else fov_distance, []
            for i_cam, (width, height) in enumerate(scene.image_sizes):
                corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=float)
                rays = rig.virtual_to_rays(i_cam, rig.pixels_to_virtual(i_cam, corners))
                far = centers[i_cam] + rays * (distance / (rays @ rig.R[i_cam, 2]))[:, None]  # a flat end, at the distance
                segments += [(centers[i_cam], f) for f in far] + [(far[k], far[(k + 1) % 4]) for k in range(4)]
        yield {'kind': 'segments', 'xyz': np.array(segments) @ R[0].T + t[0], 'colors': None}
