Tracking of LED head stages in multi camera videos, used by the BBO lab at MPI for Neurobiology of Behavior.

Given a camera calibration and one video per camera, multitrackpy finds the position and orientation of the head
stage in every frame. It does not need MATLAB or MTT files. (The MTT based tracker of versions up to 1.2 is still
available as `python -m multitrackpy.v1`, or under its former name `python -m multitrackpy.legacy`.)

# Installation

```
pip install bbo-multitrackpy
```

Videos are read with [svidreader](https://github.com/bbo-lab/svidreader), which includes support for ccv files.

# Usage

```
python -m multitrackpy CALIBRATION VIDEO [VIDEO ...] --out PREFIX [--n_cpu N]
```

 * `CALIBRATION`: calibcam calibration (`multicam_calibration.yml`).
 * `VIDEO ...`: one video per calibrated camera, in the order of the calibration.
 * `--out PREFIX`: prefix of the output files (see below).

Optional:

 * `--model FILE`: object model (LED positions on the head stage). Without it, the model is built automatically.
 * `--frame_offsets N [N ...]`: per camera, the number of frames that the camera started late (negative: early), for
   cameras that take their frames simultaneously.
 * `--time_files FILE [FILE ...]`: per camera, a file with the time of each video frame, for cameras that have gaps or
   are not synchronized. LED coordinates are interpolated between camera frames to the requested times (switch off with
   `--no_interpolation`). `--time_base FILE` sets the times that frames are computed for, the time base (default: the
   times of the first camera). The files are tables with a column that is named after its unit, like `t_us` or `time_s`,
   or just numbers (`.npy` or text), whose unit is then given with `--time_unit us|ms|s`.
   If the files do not share their zero, `--time_offsets_us N [N ...]` gives the microseconds that are added to the
   times of each camera (not to those of `--time_base`).
 * Without time files, the time is counted in frames: frame `i` of a camera is at `i` + its frame offset. The time base
   then covers all cameras, and starts at 0, or at the smallest offset if that is negative.
 * `--animal NAME`: the animal that carries the LEDs, if there are several. It is written as `animal: NAME` into the files
   that belong to it: the LEDs, the poses, and everything that is marked on the animal.
 * `--frames START STOP`: only track this range of frame indices, i.e. positions in the time base (0-based, STOP
   exclusive).

 * `--sensor_offsets X Y [X Y ...]`: crop offset of the videos on the sensor, if the videos do not store it (see
   below).
 * `--detections_dir DIR`: directory for the detections file, if it should not be next to model and poses. Typical
   use: `--out` points into a git repository (model and poses are small text files), `--detections_dir` to a
   project folder on a network drive (the detections are large and binary).
 * `--method legacy`: track as the MATLAB tool multitrack did (see below).
 * `--progress`: tqdm progress bars with rate and remaining time, one for the detection and one for the poses,
   instead of plain frame counters.

`python -m multitrackpy -h` lists all options. Paths may contain `bbo.path_management` placeholders like `{storage}`.

From Python:

```python
from multitrackpy import pipeline
result = pipeline.run(calibration, videos, out, n_cpu=8)
```

## Output

Everything that is stored about a recording is either an **object** (named points in a coordinate system,
`PREFIX_object_NAME.yml`) or a **transformation** from one coordinate system into another
(`PREFIX_transformation_FROM_to_TO.yml`). Both have a yml file as main file, and tables (csv) next to it where there
is one row per frame. Tracking gives one of each: the LEDs in their own coordinate system `tracking_leds`, and for
every frame the transformation from there into `camera_system`, the coordinate system of the calibration.

 * `PREFIX_detections.h5`: LED blobs of every processed camera frame. Reused by later runs, so videos are only read
   once; only frames that are not yet in the file are read.
 * `PREFIX_object_leds.yml`: the object `leds`, i.e. the object model that was used.
 * `PREFIX_transformation_tracking_leds_to_camera_system.yml`: the result. It says what its table holds, all
   options and the (encoded) source paths, and names the LEDs (it holds no copy of them).
 * `PREFIX_transformation_tracking_leds_to_camera_system.csv`: its table, tab separated text with one line per
   frame, made to be kept under version control (fixed number of decimal digits, same input gives the same file):

| column | |
|---|---|
| `fridx` | frame index: position in the time base, **0-based** |
| `time_us` or `time_frames` | time of the frame, from the time base: in whole microseconds with `--time_files`, else counted in frames. Results of version 4.1.0 have a column `time` without unit; they can be read |
| `status` | 0 `failed`, 1 `ok`, 2 `resolved`: ambiguous, decided by its neighbors, 3 `ambiguous`: undecided, 4 `manual`: set by hand |
| `flags` | sum of 1 `ambiguous`: frame was ambiguous, and 2 `jump`: pose jumps relative to both neighboring frames |
| `n_cams` | cameras with a usable frame |
| `x`, `y`, `z` | position `t` of the origin of `tracking_leds` in `camera_system`. **`nan` for failed frames** |
| `rx`, `ry`, `rz`, `rw` | `R` as quaternion, with the scalar part last (as in `bbo.geometry` and scipy) and `rw` ≥ 0 |
| `score` | number of LED views (LED × camera) explained by the pose, weighted by their fit |
| `n_obs`, `n_single` | LED views matched; of these with a blob of their own |
| `n_leds`, `n_leds_multi` | different LEDs matched; matched in at least two cameras |
| `rms` | rms reprojection error (px) |
| `n_unexplained` | blobs near the head stage that the pose does not explain |
| `match` | only with `--out_match`: per camera (separated by `\|`) one digit per LED, 0: LED not found, 1: found, 2: found in a blob shared with other LEDs |

 * `PREFIX_transformation_tracking_leds_to_camera_system_candidates.csv`: all candidate poses of ambiguous frames
   (`fridx`, `candidate`, `selected`, pose, `score`).

For all transformations, `convention: x_to = R @ x_from + t` with the coordinate systems in `from` and `to`. The entry
`pose` of the main file names the columns of `t` and `R`: `{t: [x, y, z], quat: [rx, ry, rz, rw]}`. Older results have
rotation vectors (axis × angle in rad), `{t: [x, y, z], rotvec: [rx, ry, rz]}`, and no such entry; they can be read, and
are converted when they are saved again. `unit` is that of the calibration, cm if it does not name one.

Files of versions before 3.0 (`PREFIX_model.yml`, `PREFIX_poses.*`) are not read.

Positions are written with 4 and quaternions with 5 decimal digits (1 µm for a calibration in cm); change this
with `--out_decimals_position N` and `--out_decimals_rotation N`. A recording of 700,000 frames gives a table of
about 65 MB.

```python
from multitrackpy.results import TrackingResult
result = TrackingResult.load('PREFIX_transformation_tracking_leds_to_camera_system.yml')
# result.R, result.t, result.status, result.model (the LEDs), result.led_positions(), ...
poses = result.transforms()  # the same as bbo.geometry.RigidTransform, NaN for frames without pose
```

Paths stored in the files are encoded with `bbo.path_management`, so results can be used on any computer.

## Looking at a result (GUI)

```
pip install bbo-multitrackpy[gui]
multitrackpy-gui PREFIX_transformation_tracking_leds_to_camera_system.yml
```

(or `python -m multitrackpy.gui RESULT`; any file of the result can be given) opens the result with one view per
video and a 3d view. The menu "Views" has an entry for each that shows and hides it (as does closing it); videos that are
hidden are not read. Views can be dragged to another place or out of the window, by their title. "Views > Tile docked
views" arranges those inside the window in a grid, "Redock and tile all views" also brings the others back. The program
starts with the standard arrangement, unless "Views > Remember window arrangement" is checked. The scene list on the left says what is shown in the 3d views and projected into the videos: objects (the LEDs, marked objects),
their trajectories, coordinate systems and the cameras.

The field "Time" shows the time of the current frame, in seconds, or counted in frames if there are no files with frame
times. A time that is typed there becomes the closest one in the time base. Each video shows its frame that is closest to
this time, with the number of that frame above it, or is black ("no frame") if it has none there. If the files with frame
times are not found, all videos are black, since it is not known which of their frames belong to the poses.

The timeline shows the status of all frames, and above it what is chosen with "Show": quality measures, and pitch, roll
and yaw of `anat` (of `tracking_leds` as long as there is no anatomy) in the base coordinate system of the 3d view
(pitch: nose up, roll: right side down, yaw: to the left is positive), and the position `x`, `y`, `z` of the head in it:
of the point between the eyes, or, as long as there is no anatomy, of the point where the struts of the LEDs meet. There is more space for it outside of the window.
`N` / `P` jump to the next / previous frame that is failed, undecided or flagged as jump, the arrow keys step by 1 (with Shift 10, with Ctrl 100) frames. In the 3d view, a click on a trajectory goes to its
frame, and a click on a point selects it; "View" looks at the scene from one of the cameras, as in its video (without
lens distortion), until the view is turned or zoomed. `Z` switches a lens on that enlarges the video around the cursor.

The space bar plays and stops, at the speed chosen next to the button. Frames are left out if the videos cannot be read
that fast; "every frame" shows all of them, as fast as they can be read. Only videos with a view on the screen are read.
If playing is slow, `multitrackpy-gui RESULT --benchmark` measures for about a minute whether reading, drawing or the 3d
view takes the time.
Every video has its own **range** (the values between a lower and an upper limit are spread from black to white) and
**gamma** (above 1: dark parts become brighter), behind the button "Range" above it. They only change how the video is
shown. They stay for the next result that is opened; "Views > Remember range and gamma" also keeps them, per camera, for
the next start of the program. **Average** shows the mean of many frames instead of single ones, spread over the
recording or around the current frame. Together with a narrow range ("Auto") this shows dark things that are lost in the
noise of single frames, e.g. for marking the xy plane.

Videos and detections are optional. Views without video are black, with everything that is projected into them, and
marking works there, too. Without detections, no blobs are shown, and nothing can be tracked again: "Track around",
tracking with other LEDs, and taking back a correction that was made in an earlier session are refused. If the files
are at another place on this computer, "Locate
missing files..." (below the note about them, or in the menu "File") asks for their folder, or one further up; without
the calibration nothing can be shown, so it is asked for when opening. Files are only accepted if they are the same as
when the tracking ran (videos: size, others: hash). The place is remembered, also for other recordings that were moved
in the same way. The result itself is not changed. This and the last results are remembered per computer, not in the
files of the result.

**Marking** (dock "Marking"): "New..." creates an object, i.e. named points that are either fixed in the room
(`camera_system`) or move with the LEDs (`tracking_leds`). With the tool "Mark" (`M`), a left click in a video
sets the selected point there, dragging moves a click, and a right click removes the click under the cursor; `.` and
`,` select the next and previous point. A point needs clicks in at least two views; for a point on the animal these can be views at
different frames. The dashed lines show where the selected point has to be according to its other clicks. Two
kinds of objects define a coordinate system:

- an **xy plane** (three or more points on the floor, one after the other around an area): `xyplane`, with the origin at
  the first point and x towards the second. The normal (z) is determined using the right-hand rule; the dock warns if it
  points away from the cameras. If the outline crosses itself, there is no `xyplane`. The area between the points is drawn,
  e.g. the arena if its corners are marked; with three points, the fourth corner is that of a parallelogram. The coordinate
  system is that of the marked plane and nothing more: what an experiment calls its world is defined from it elsewhere (a
  transformation `xyplane` → `world`, e.g. in a dataset of behaviortracking);
- an **anatomy** (`eye_left`, `eye_right`, `nose`): `anat`, with x forward, y left, z up, the origin between the
  eyes, and forward pitched up from the eyes–nose line by the pitch offset (none 0°, rat 30°, mouse 40°, or
  custom).

A **rectangle** (`corner0` ... `corner3`, one after the other around it; for a screen from its upper left corner
clockwise, as seen from its front) can live in either system. The best rectangle through the corners is drawn, with its
size and the distance of the corners from it in the dock; three corners are enough. For fixed rectangles, it is stored
in the object file as `rectangle: corners`, next to the corners as they were marked.

"..." next to it removes an object (its files are deleted with the next save) or **imports** one from another
recording, e.g. the xy plane of the same calibration, or the anatomy of the same animal and head stage. The positions
of its points are taken over, not its clicks, which belong to the frames of the other recording; clicks made here
replace them. Objects in `camera_system` need the same calibration, those in `tracking_leds` LEDs that fit. If the LEDs
are not exactly the same (they are not if both recordings found theirs independently), their differences after a rigid
alignment are shown, and there are two ways:

- **Import aligned**: the points are moved by the alignment, the poses stay as they are.
- **Track again**: the LEDs of the other recording replace those here, and the points are taken over as they are. The
  poses are converted to the new LEDs and refined with the detections, as by `replace_model` (see below). This needs the
  detections, and corrections have to be saved before. Objects imported earlier are converted. Like any other change, it
  can be undone, and files are only written with the next save.

Ctrl+Z takes a step back, Ctrl+Shift+Z makes it again, Ctrl+S writes `PREFIX_object_NAME.yml` (with the clicks in `_marks.csv`) and the
transformations `PREFIX_transformation_camera_system_to_xyplane.yml` / `..._tracking_leds_to_anat.yml`. From
Python, `multitrackpy.transformations.read` and `chain` give the transformations between all coordinate systems.

These two files say what the axes are and how they were found:

```yaml
from: camera_system
to: xyplane
axes: enu
rule: {method: plane_fit, normal: right_hand, origin: p0, up: normal, east: [p0, p1], north: orthogonal,
       steps: [up, east, north]}
```
```yaml
from: tracking_leds
to: anat
axes: flu
rule: {method: eyes_nose, origin: eyes_center, forward: [eyes_center, nose], left: [eye_right, eye_left],
       up: orthogonal, pitch_offset: rat, pitch_offset_deg: 30.0, steps: [forward, left, up, pitch_offset]}
```

- `axes`: what x, y and z are: east-north-up or forward-left-up. East and north are only compass directions if the rule
  says so; `east: [p0, p1]` is just the direction between two points.
- `method`: `plane_fit` fits a plane to all solved points; its `normal` follows from their order by the right-hand rule.
  `eyes_nose` uses the eyes and the nose; `eyes_center` is the point between the eyes.
- `steps`: the keys that set or turn the axes, in this order. An axis is made perpendicular to those of the steps before
  it, so only the first one is exactly as given.
- Values of an axis: `normal` (of the plane), `[a, b]` (from point a to point b), or `orthogonal` (by the right-hand rule
  from the other two).
- `pitch_offset` turns the axes of the steps before it around `left`; a positive angle turns `forward` up.

**Objects from other sources** need no clicks and do not have to be triangulated. Put a file `PREFIX_object_NAME.yml` next
to the result, and it is shown when the result is opened. This is all that a fixed object needs, here a screen (three
corners are enough):

```yaml
format: behaviortracking-object
coordinate_system: camera_system   # or tracking_leds
kind: rectangle                    # without it: just points, with any names
unit: cm                           # optional, but then it has to be that of the recording
points:
  corner0: {coords: [-10, 18, 12]}
  corner1: {coords: [10, 18, 12]}
  corner2: {coords: [10, 18, 0]}
```

and this a dynamic one, with the positions in a tab separated table with the columns `fridx` (0-based), `point`, `x`, `y`,
`z` (others are ignored):

```yaml
format: behaviortracking-object
coordinate_system: camera_system
time: dynamic
files: {points: PREFIX_object_NAME_points.csv}
```

Optional are `kind` (with the point names that it needs, e.g. `eye_left`, `eye_right` and `nose` for `kind: anatomy`),
`animal` (the one it belongs to, if there are several), `name` (default: the one in the file name), `point_names` (the
order of the points; default: as in the file), the comment header, the clicks (`files: marks`), and what is known about
the quality of a point: `n_views`, `ray_distance`, `pixel_error`. An `xyplane` or `anatomy` defines its coordinate system without a transformation file. Points without clicks
stay where the file has them; clicks made in the GUI replace them.

The formats of objects and transformations are called `behaviortracking-object` and `behaviortracking-transformation`,
because they are not specific to multitrackpy. Files with their former names, `multitrackpy-object` and
`multitrackpy-transformation`, are read as well.

**Correcting** (dock "Correction") changes the pose of the current frame:

- **Use candidate**: takes one of the alternative poses of an ambiguous frame. The selected one is shown in the videos.
- **Mark LEDs** (`L`): select an LED in the list (or with `1`...`9`, `.`, `,`) and click it in the videos; a right
  click removes a mark. Marks snap to the centre of the blob under the cursor. The pose is solved from three LEDs
  that are not on one line, seen by at least two cameras, with four views in total; the other LEDs are then matched
  to their blobs.
- **No pose** rejects the pose of the frame; **Remove correction** goes back to what tracking gives.
- **Track around** follows the pose of the frame forwards and backwards, for a wrong stretch around it. It ends where
  the poses agree already, or at another correction.

Ctrl+S writes the poses again, and the corrections as `PREFIX_corrections.csv`. Tracking again with the same prefix,
or with `replace_model`, applies this file, also if the LEDs got other names or another coordinate system. Poses
found by "Track around" are stored in the poses only, not in this file. After editing it by hand:

```
python -m multitrackpy.apply_corrections RESULT [--track_around N]
```

This also works without the detections, unless poses have to be tracked (`--track_around`, or a correction that was
taken out of the file). New marks then give the pose alone, which is less exact than together with the blobs; poses that
fit to their correction already are not changed.

## Tracking from a dataset file

Instead of calibration, videos, `--out`, times and offsets, a dataset file of the framework
[behaviortracking](https://github.com/bbo-lab/behaviortracking) can say what to track
(`pip install bbo-multitrackpy[dataset]`):

```
python -m multitrackpy --importer behaviortracking DATASET.yml [GROUP/NAME] [--n_cpu 8 ...]
multitrackpy-gui --importer behaviortracking DATASET.yml [GROUP/NAME]
```

`GROUP/NAME` is an entry of `results` of a camera group. It can be left out if only one names multitrackpy as its program.

```yaml
camera_groups:
    ohcams:
        calibration_path: calibration/multicam_calibration.yml
        offset_ms: 100
        videos:                                     # in the order of the calibration
            cam1: {video_path: cam1.ccv, times_s_path: times.txt}
            cam2: {video_path: cam2.ccv, times_s_path: times.txt, offset_ms: 5}
        results:
            multitrackpy_M1:
                program: multitrackpy
                prefix_path: tracking/M1_260902     # --out
                animal: M1                          # --animal
                options: {frames: [0, 20000], pose_gate: 3.0, model_path: leds.yml}
```

- The dataset gives calibration, videos, where to write, the animal, and when the frames are: `times_path` of the videos with
  their offsets (`--time_files`, `--time_offsets_us`), or without times their offsets in whole frames (`--frame_offsets`).
- `options` are the other arguments of the command line, by their names; `model_path` and `detections_dir_path` for the two
  that are paths. Arguments that are given on the command line in addition win against them. What the dataset gives itself
  cannot be given again.
- The times of the result are those of the camera group: with the offsets of its videos, but without the offset of the group
  (`offset_ms: 100` above). The framework adds that one when it reads the result, so it can be changed without tracking again.
- An entry that has a result already is not tracked again. The message says whether that result was made from the
  calibration, videos, times and offsets that the dataset names now. To track again, remove its files, or give the entry
  (e.g. in a variant of the dataset) another `prefix_path`.
- Videos with a pipeline in the dataset cannot be tracked yet.

Only `importer/behaviortracking.py` knows the framework. Another file in `importer/` is another way to say what to track,
chosen with `--importer NAME` (see `importer/__init__.py`).

## Replacing the object model

```
python -m multitrackpy.replace_model RESULT NEW_MODEL.yml [--out NEW_PREFIX] [--n_cpu N]
```

(`RESULT`: `PREFIX_transformation_tracking_leds_to_camera_system.yml`) tracks again with another object model (e.g. a corrected one, or one in another coordinate system). The detections
are reused, no video is read. If at least four LEDs of the new model are at the same place as in the old one (in
whatever coordinate system and order), the old poses are converted to the new model and only refined, which is
about three times faster and keeps the decisions of the old tracking; frames where a converted pose does not hold
are searched as usual. `--from_scratch` searches all frames anew. Without `--out`, the existing model and poses are
replaced. From Python: `pipeline.replace_model(poses, model, ...)`; the conversion alone is
`tracker.model_transform` / `tracker.transfer_poses`.

## Legacy method

`--method legacy` reproduces the tracking of the MATLAB tool multitrack (MTT files) in Python, for comparison with
old results:

1. "Python detection v1" (detection type 1): bright pixels are grouped into blobs, blobs are triangulated, and the
   points are matched to the model by their distances; independent of other frames.
2. The MATLAB image fit (types 0 and 2): starting from a solved frame at most 5 frames away, the pose is optimized
   with fminsearch such that the projected LEDs fall on bright pixels, first forward through the recording, then
   in reverse for the frames that are still unsolved.

The legacy method works on the images, so every frame is read again (about 0.7 s per frame and CPU core), and it
needs an object model (`--model`; without one, the automatic model is built first). The pose table gets the
columns `detection_type`, `legacy_error` and `legacy_error3d` instead of the quality columns. `--legacy_...`
options set the thresholds; the defaults are those of MATLAB. See `multitrackpy/methods/legacy.py` for details,
including the one pixel shift of the MATLAB image fit that is reproduced by default (`--legacy_one_based_pixels 0`
switches it off).

## Import into MATLAB (MTT files)

```
python -m multitrackpy.matlab_export PREFIX_transformation_tracking_leds_to_camera_system.yml
```

writes `PREFIX_poses.mat`,

and in MATLAB, with bboanalysis_m and the folder `matlab` of this repository on the path:

```matlab
import_multitrackpy('untracked.mtt', 'PREFIX_poses.mat', struct('out', 'tracked.mtt'));
```

puts the object model and the poses into an MTT file that already has videos, calibration and time base. Frame
index `fridx` becomes time point `fridx + 1`. Imported frames get detection type 5 (or 0/1/2 for the legacy
method), which multitrack does not overwrite. See `help import_multitrackpy` for options.

If they were marked, the xy plane and the anatomical points come along:

- The xy plane becomes `mt.xyplane`. MTT files have z pointing down, so it is `xyplane` turned by 180° around x: same origin
  and x axis, but y and z reversed.
- Eyes and nose become the labelled points `le`, `re`, `ln` and `rn` of the object model. MTT files have two nostrils
  instead of a nose, both get its position. The pitch offset of `anat` is not stored in MTT files: there, it is an option
  of the analysis (`pitch_bias`, `species`).

## Where a result comes from

All object and transformation files, and their tables, start with a comment header in the format of `bbo.header`:

```
# generator: multitrackpy
# generator_version: 4.4.0
# generator_commit: 22e3466               (if run from a git checkout; "+modified": uncommitted changes)
# dep-file_calibration: {storage}/.../multicam_calibration.yml
# dep-hash_calibration: 2356bdfe...       (sha256 of the file)
# dep-file_leds: ./PREFIX_object_leds.yml (poses: LEDs and detections they were made from, with hash)
# dep-file_video0: {storage}/.../cam1.ccv
# dep-size_video0: 1117149459268          (videos are too large to be hashed: size in bytes)
# dep-file_time0: {storage}/.../cam1.txt  (only with --time_files: one per video, and time_base with --time_base; with hash)
# header_version: 0.2
```

Paths are encoded with `bbo.path_management`. `bbo.header.check_header(file)` checks that the files a result was
made from are still the same, and warns if the file was written by another version (or commit) of multitrackpy
than the one installed. The header holds no date, so the same run gives the same files. The main file of the
result additionally lists the versions of the packages involved (`meta: versions`).

### Moving results

Files in the folder of the result are named relative to it (`./PREFIX_object_leds.yml`), in the headers and in
the yml files. So objects and transformations do not depend on where they were written, and can be moved, e.g.
from a temporary result folder into a git repository, if

- they are moved together, and
- they keep their names (choose the prefix when running, not afterwards).

Everything else is named by its full (encoded) path and should be at its final place when the tracking runs: the
videos, the calibration, and the detections if they are not kept with the text files (`--detections_dir`, e.g. a
folder on the storage, while model and poses go into a repository). A file that is not found at its recorded
place is also accepted next to the result, under the same name, if it has the recorded hash; this way a calibration
that was moved can be copied along. `check_header` raises `bbo.header.MissingDependencyError` for a file that is
not found, and another `DependencyError` for one that has changed. With `check_header(file, missing='warn')` files that
are not found, e.g. detections that were not copied along, only give a warning, and all others are still checked (bbo
0.10.1 or newer).

To read the pose table with other tools, skip the comment lines: `pandas.read_csv(file, sep='\t', comment='#')`,
`numpy.loadtxt(file, skiprows=..., delimiter='\t')`, in MATLAB
`readtable(file, 'FileType', 'text', 'Delimiter', '\t', 'CommentStyle', '#')`.

## Cropped videos

Calibrations refer to the full camera sensor, while videos may store a cropped region of it. The position of the
crop is taken from the video metadata as provided by svidreader (for ccv files, `sensor.offset` of the file header)
and applied whenever pixels are converted to viewing directions or back. The offsets that were used are printed at
the start and stored in the main file of the result. For videos that do not carry this information, give
`--sensor_offsets X Y` (one pair for all cameras, or one pair per camera).

# How it works

1. **Detection.** Each camera frame is reduced to a list of bright blobs (after removing the local background glow).
   Blobs are split at brightness peaks where possible.
2. **Object model.** Unless supplied, the LED positions on the head stage are determined from a few thousand frames
   spread over the recording (`--model_frames`):
   * Clean blobs (single, seen by three cameras, unambiguous) are triangulated per frame. The points that move
     rigidly together over the frames give a first, usually incomplete, rigid model.
   * With it, the pose of each of these frames is solved. With known poses, every blob is a ray in object
     coordinates, and every light source that is fixed to the head shows up where rays of many frames meet - also
     LEDs that are hardly ever seen cleanly in a single frame. No frame needs to show all LEDs.
   * Light sources other than the strut LEDs can be fixed to the head (e.g. eye camera illumination). The LEDs are
     picked by their arrangement: three straight struts of 2-3 LEDs that meet in a common hub, whose ends are the
     outermost light sources.

   `--model_triangulation unsorted` replaces the first of these steps by the general triangulation of calibcamlib
   (`Camerasystem.triangulate_unsorted`), which does not drop ambiguous blobs but gives each blob to the point
   that most cameras agree on. It finds enough points in about 1.7 times as many frames, at the price of a less
   accurate first model; after the second step the models were equivalent in the recording this was compared on.
   It may help where the default (`clean`) finds too few frames ("Only N frames with at least 4 clean LED
   points").

   The model file lists, for verification, in how many frames each LED was seen and how well its views agree
   (`led_support`, `led_spread`), and the other rigid light sources that were found (`other_rigid_points`).
3. **Pose.** Per frame, pose hypotheses come from triangulated blobs whose distances match model LEDs, and from the
   previous frame. Each hypothesis is refined directly on the blobs of all cameras and scored by the LED views it
   explains. LEDs that are close in an image **merge into one blob**; the pose fit allows several LEDs to share a
   blob, which then constrains their common center.
4. **Ambiguities.** If a clearly different pose explains a frame about as well as the best one (e.g. only parts of
   the head stage are visible), the frame is flagged, and decided afterwards from unflagged neighboring frames.

Reading the videos takes by far the most time (every pixel of every frame is read once); everything after the
detection takes minutes and can be repeated with other options without reading videos again.

## Orientation of the object model

Automatic models are brought into a canonical coordinate system, so that models are reproducible:

 * The LEDs are grouped into three straight struts. The outer LED of each strut is the one at its far end.
 * The reference strut is the one with a different number of LEDs than the other two.
 * Origin: outer LED of the reference strut. The three outer LEDs span the plane z = 0, the inner LEDs are at +z.
 * +x: direction of the reference strut, from inner to outer LED, projected into that plane. y = z × x.
 * LED order: reference strut, strut at -y, strut at +y; outer LED first.

With the reference strut pointing forward and the struts sloping down towards the head, this is x: forward, y: right,
z: down. See `multitrackpy/objectmodel.py` for the rules used if struts have equal numbers of LEDs or no struts are
found.

To supply a model, write a yml file with `space_coords: [[x, y, z], ...]` (in calibration units). It is used as is.
(The model files that multitrackpy writes store the LEDs as named `points`, in the format of marked objects, see
`multitrackpy/markedobjects.py`; both forms are read.)

# Code structure

Each step is a module with one job, and the steps only meet in `pipeline.py`:

| module | job | knows about |
|---|---|---|
| `detection.py` | video frames → blobs per camera frame; the detections file | videos |
| `cameras.py` | calibration: pixels ↔ viewing rays, projection | calibcamlib |
| `timing.py` | the time of each frame index, and which camera frames belong to it | frame times |
| `observations.py` | blobs of all cameras at a frame index, undistorted | the three above |
| `pose.py` | pose of the model in one frame from its blobs | observations of one frame |
| `tracker.py` | poses over frames, decisions on ambiguous frames | `observations`, `pose` |
| `objectmodel.py` | object model, canonical coordinates, model from 3d point sets | - |
| `modelbuilder.py` | object model from the blobs of many frames | `observations`, `tracker`, `objectmodel` |
| `results.py` | `TrackingResult` and its text files | - |
| `corrections.py` | poses corrected by hand: their file, pose from marked LEDs | `observations`, `pose`, `tracker` |
| `methods/` | tracking methods behind one interface (`new`: `tracker`; `legacy`) | a `Recording` |
| `pipeline.py` | complete runs: files, order of the steps | all |
| `importer/` | what to track from another file than the command line (`--importer`) | the format of that file |

What is done with a result, each layer only using those above it:

| module | job |
|---|---|
| `triangulate.py`, `frames.py` | clicks → 3d points; points → coordinate systems |
| `markedobjects.py`, `transformations.py` | the two types of files: objects, and transformations between coordinate systems |
| `kinds/` | what a marked object is meant for (xy plane, anatomy, rectangle), and what follows from it |
| `sources.py`, `locations.py` | the files that a result was made from, and where they are on this computer |
| `scene.py`, `things/` | coordinate systems and how they move; what can be shown in them, as geometry |
| `session/` | an open result and the changes to it (marking, correcting, tracking again), with undo and saving; can be used from scripts |
| `gui/` | the program around a session. Only this folder needs Qt |

Shared helpers: `geometry.py` (rigid transforms, rays, point sets on plain arrays), `options.py` (option
dictionaries; unknown option names are rejected), `parallel.py` (work packages on several processes), `paths.py`,
`plugins.py` (see below), `progress.py`, `provenance.py`, `textio.py`. `v1/` is the unchanged tracker of multitrackpy 1.x.

## Adding something with a file

Some parts are one file each in a folder of the package. Adding a file adds the part, removing the file removes it;
nothing else has to be changed:

| folder | a file there is | it appears |
|---|---|---|
| `gui/curves/` | one or more curves over the frames | in the timeline, under "Show" |
| `gui/panels/` | a dock with its menu entries, and possibly a tool for the mouse in the videos | in the window and the menu "Views" |
| `kinds/` | a kind of marked objects: its points, what is drawn and said about it, the coordinate system that it defines | under "New...", in the scene list, as base of the 3d view |
| `things/` | something that can be shown in 3d and in the videos | in the scene list |
| `methods/` | a tracking method with its options | as `--method NAME`, with its options in `--help`; in `pipeline.run` |

**What to write** is said in the `__init__.py` of each folder, with a complete example of 10 to 25 lines that can be
copied into a new file. A file that does not work is left out and reported (in the terminal, and in the dock "Frame"), and
the rest goes on without it. Files whose names start with `_` are not loaded, for code that several files share; a number
`ORDER` in a file sets its place among the others. A result can still be opened without the file that it was made with:
objects of a missing kind are shown as points, poses of a missing method can be viewed and corrected.

To exchange another part:

 * **Detector**: anything that fills a `detection.Detections` (per blob: x, y, area, number of blobs in its bright
   region) works with the rest; `observations.ObservationSource` is the only code that reads it.
 * **Triangulation for the model**: a function `(rig, cam_blobs, linedist_thres, cluster_dist, min_cams,
   max_area_ratio) -> points (K, 3)` in `modelbuilder.TRIANGULATIONS` becomes a value of `--model_triangulation`.
 * **Pose solver per frame**: `tracker` uses `PoseSolver.solve(observations, prior, search)` and the candidates it
   returns.

# Tests

```
python tests/test_synthetic.py
python tests/test_legacy.py
python tests/test_frames.py
python tests/test_corrections.py
python tests/test_gui.py
python tests/test_extensions.py
python tests/test_importer.py
```

`test_extensions.py` runs the examples of the folders above, files that do not work, and the program without each of the
files. `test_importer.py` needs the framework behaviortracking.

# License

Copyright (c) 2021, BBO lab @ Max Planck Institute for Neurobiology of Behavior — caesar.

multitrackpy is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version (GPL-3.0-or-later). It is distributed without any warranty. See `LICENSE`.

`multitrackpy/v1/rigid_body_transform_3d.py` carries its own copyright notice and license.
