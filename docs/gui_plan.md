# Plan: multitrackpy GUI

Status: proposal. Open decisions are collected at the end. Implemented so far (branch `gui`), because it does not
depend on any of the decisions: the geometry of milestone 0 on plain arrays, `multitrackpy/triangulate.py` (points
from clicks) and `multitrackpy/frames.py` (plane fit, world and anatomical systems, applying them to poses), with
`tests/test_frames.py`. File formats and everything with Qt are not started.

## Purpose

A desktop program to

1. **check** a tracking result against the videos,
2. **correct** frames by marking LEDs by hand,
3. **mark other things** in the videos and turn them into geometry, regularly:
   - points on the arena floor (or any other horizontal plane) → a **gravity based world coordinate system**, in
     place of the one of the calibration (camera 0);
   - eyes and nose of the animal (or other anatomical features) → an **anatomical coordinate system** of the
     head, in place of the one of the object model (LEDs).

It lives in this repository as `multitrackpy.gui`, installed with `pip install bbo-multitrackpy[gui]`.

## Principles

- **The GUI holds no logic of its own.** Everything that computes (triangulating marks, fitting a plane, deriving
  a coordinate system, solving a pose from marked LEDs, tracking again) is a function in the core package,
  testable without a display and usable from scripts and on the cluster. The GUI collects clicks and shows
  results.
- **Imports go one way.** Nothing outside `multitrackpy/gui/` imports Qt or the GUI. A missing extra can never
  break a cluster run.
- **What the user clicks is source data.** Marks and corrections are stored as text files next to the result, in
  pixels, as clicked. Everything derived from them (3d points, planes, coordinate systems, corrected poses) can
  be computed again from these files, also after tracking again.
- **The tracked poses stay what they are.** Poses remain in calibration coordinates and in the coordinate system
  of the object model. Other coordinate systems are separate, small files that are applied when reading or
  exporting (as `coordinate_R/T` and `rotate_to_xyplane` do in MATLAB). See decision 1.
- **Files follow the existing rules**: tab separated tables and yml, comment header with sources
  (`provenance.py`), files of one result named relative to each other so that they can be moved together.

## Technology

| | Choice | Reason |
|---|---|---|
| Toolkit | PySide6 | As bob2; installed in the `bbo` environment (6.11). |
| 2d views, plots | pyqtgraph | As bob2; installed (0.14). Fast image display, zoom/pan, overlays, large line plots. |
| 3d view | `pyqtgraph.opengl` | Same library; needs PyOpenGL in addition (not installed yet). |
| Videos | svidreader | As everywhere in multitrackpy. |

```toml
[project.optional-dependencies]
gui = ["PySide6>=6.6,<7", "pyqtgraph>=0.13.7,<0.15", "PyOpenGL"]

[project.gui-scripts]
multitrackpy-gui = "multitrackpy.gui.app:main"
```

Start: `multitrackpy-gui [PREFIX_poses.csv]` or `python -m multitrackpy.gui`.

## What is opened

A **result**: `PREFIX_poses.csv`. From it (`_poses.yml`, headers) the program finds the model, the calibration,
the videos, the detections and the frame map (offsets or time files), with `provenance.find`, i.e. also after the
text files were moved. What is not found is asked for once and remembered per computer (not in the result files).

The program degrades instead of refusing:

| Missing | Effect |
|---|---|
| Videos | Views show blobs and overlays on an empty canvas of the sensor size. Checking by image and marking of anatomy are not possible. |
| Detections | No blobs, no snapping to blobs, no tracking again. Manual poses still work. |
| Poses (new recording) | Later: open calibration + videos alone, to mark a ground plane before anything is tracked. |

## Window layout

```
+--------------------------------------------------------------------------------------------+
| Menu / toolbar: open, save, undo, redo | tool: navigate, mark LEDs, mark points | frame: 1234 |
+----------------+---------------------------------------------------------+-----------------+
| Mark sets      |  MDI area                                               | Frame           |
|  Ground plane  |  +-----------+ +-----------+ +-----------+              |  status, flags  |
|   p1 p2 p3 ... |  | cam 1     | | cam 2     | | 3d        |              |  score, rms     |
|  Anatomy       |  |           | |           | |           |              |  LEDs x cameras |
|   eye_l eye_r  |  +-----------+ +-----------+ +-----------+              |  candidates     |
|   nose         |  +-----------+ +-----------+                            |                 |
|  ...           |  | cam 3     | | cam 4     |                            | Coordinates     |
|                |  +-----------+ +-----------+                            |  world: ...     |
|                |                                                         |  object: ...    |
+----------------+---------------------------------------------------------+-----------------+
| Timeline: status strip | score / rms / jump plot | marks and corrections | zoom, range      |
+--------------------------------------------------------------------------------------------+
```

- **MDI area** (`QMdiArea`): one subwindow per camera video and one (or more) 3d views. Tile, cascade, maximize
  one, close and reopen from a "Views" menu; the arrangement is remembered. A second subwindow of the same camera
  is allowed (e.g. overview and zoom on the head).
- **Docks** around it: mark sets (left), frame and coordinate information (right), timeline (bottom). Docks can be
  moved, floated and hidden.
- One **current frame index** (`fridx`) for all views. Each camera view shows the frame of its video that belongs
  to it (frame map: offsets, or frame times; with interpolation the nearer frame, and the overlays at the
  interpolated time).

### Video view

- Image with zoom (wheel, at the cursor) and pan; "fit", "1:1", "follow the object" (keeps the projected model
  centred, for a small zoomed window on the head).
- Levels and gamma per view: LEDs are saturated points on a dark image, anatomy needs the dark range stretched.
  Presets "LEDs" and "anatomy".
- Overlays, each switchable:
  - detected blobs (outline by area; blobs sharing a bright region marked),
  - projected LEDs of the current pose with their names, coloured by match (found / shared blob / not found),
    line from each LED to its blob (reprojection error),
  - the alternative poses of an ambiguous frame, in other colours,
  - marks of all mark sets, with names; triangulated points reprojected, with the line to the click (residual),
  - the epipolar line of the mark that is being placed, from the views where it is already set,
  - axes of the coordinate systems (calibration, gravity world, model, anatomical) and a grid of the ground plane.
- Pixel position and value under the cursor in the status bar.

### 3d view

- Cameras (frustums with numbers), LEDs of the current pose and struts, a decimated trajectory (coloured by time or
  status), triangulated marks, the ground plane as a grid, axis triads of all coordinate systems, optionally the
  other rigid points of the model (`info: other_rigid_points`).
- Shown in calibration coordinates or in the gravity world (then with z up), switchable.
- Orbit, pan, zoom; "view from camera N"; "centre on object".
- Clicking a trajectory point jumps to its frame.

### Timeline

- Strip with the status of every frame (ok, resolved, ambiguous, failed, manual), downsampled to the width.
- Plots of the quality columns (score, rms, n_leds, ...) and of the jump flag; which ones is selectable.
- Ticks where marks and corrections are.
- Navigation: step 1 / 10 / 100, play (as fast as frames arrive), jump to the next / previous frame that is
  failed, ambiguous, flagged as jump, below a score, or corrected. Keys for all of these.

## Marks: one concept for everything that is clicked

A **mark** is one click: *point NAME of mark set SET, seen by camera C at frame F, at pixel (x, y)*.

A **mark set** groups points and says what they are attached to. This decides how clicks become 3d points:

| Kind | Attached to | A 3d point comes from | Used for |
|---|---|---|---|
| `world` | the room (static) | rays of all its clicks, in calibration coordinates. The frame does not matter, so the views can be taken at different times, whenever the point is visible. | ground plane, arena, screens, objects |
| `object` | the tracked object (rigid) | rays of all its clicks, each brought into model coordinates with the pose of its frame. Views from many frames and cameras add up to one point in model coordinates. | eyes, nose, anatomical features, implant parts |
| `frame` | nothing (moves freely) | rays of the clicks of one frame; one point per frame. | later: other animals, moving objects |
| `leds` | the LEDs of the model | not triangulated: a 2d position of LED i in camera C at frame F. | correction of poses |

Points of `world` and `object` sets are solved as the point closest to all rays (least squares), with the
distance of every ray reported back to its click: a wrong click shows as a large residual and can be removed or
redone. `object` sets need a pose at the frames of their clicks; clicks at frames without pose are kept but not
used. Because `object` points average over many frames, they also average the pose noise.

### Marking in the GUI

- Choose the tool "mark points", a mark set and a point in the dock (or "next free point"); click in a video view.
  The epipolar lines appear in the other views; click there.
- Drag a mark to move it, Delete removes the click under the cursor, a context menu removes the point everywhere.
- Zoom lens under the cursor while a button is held, for sub pixel placement; arrow keys nudge.
- New mark sets from **templates** (below), or free: a name, a kind, and points added as needed.
- The dock lists per point: number of views, residual (px and calibration units), and warns below two views or at
  small angles between the rays.

### Files

Next to the poses, moved together with them:

```
PREFIX_marks.csv     the clicks:  set  point  fridx  camera  x  y     (pixels of the video, 0-based, as detections)
PREFIX_marks.yml     the mark sets: kind, template, order and description of the points; table description
```

Header: calibration (hash), videos (size); for `object` sets nothing more, the poses are a dependency of the
derived files, not of the clicks.

## Coordinate systems

Two small, separate kinds of file. They are the regular products of the two regular tasks.

### Gravity based world: `NAME_world.yml`

A rigid transformation calibration coordinates → world, `X_world = R @ X_cal + t`, with z along gravity.

- **From**: a `world` mark set made from the template "horizontal plane":
  - `plane` points: any number ≥ 3, not on a line, each seen by ≥ 2 cameras (the MATLAB rule). The plane is fitted
    to all of them (least squares); the distance of every point from it is shown.
  - optional `origin` and `x` points: where the origin is and where +x points. They need not lie on the plane
    (they are projected onto it), and need not belong to the plane that defines gravity: a table or a water
    surface gives the direction of gravity, a mark on the arena floor the origin and the height.
- **Rule** (decision 2): z is the plane normal, pointing up (to the side of the cameras). Without `origin`: the
  centroid of the plane points. Without `x`: the x axis of camera 0, projected onto the plane.
- **Belongs to the calibration, not to a recording**: one file serves all recordings of that calibration. It is
  stored where the user chooses (suggested: next to the calibration), with the calibration (hash) and the marks
  file in its header. A result refers to it by path.
- Stored: R, t, the plane, the 3d points with their residuals, and the rule that was used.

### Anatomical system of the object: `NAME_anatomy.yml`

Points in model coordinates, and a rigid transformation model → anatomical, `x_anat = R @ x_model + t`.

- **From**: an `object` mark set made from a template, first "eyes and nose": `eye_left`, `eye_right`, `nose`.
  Further points (ears, skull landmarks, implant parts) can be added to the set; they are stored and transformed,
  but do not enter the rule.
- **Rule** for eyes and nose (decision 3): origin at the midpoint of the eyes; y from the left to the right eye; x
  towards the nose, made perpendicular to y; z = x × y, which points down. This is the orientation that the
  canonical object model already aims at (x forward, y right, z down), now tied to the animal instead of the LEDs.
  Note what this fixes: the plane through both eyes and the nose is z = 0, so "forward" is the direction of the
  nose as seen from the eyes, not e.g. the direction of the skull base. Another definition of pitch needs a
  further point or a fixed angle.
- Rules are small named functions (`three_points`, `eyes_nose`, ...) in the core, so that other templates only
  add a list of point names and choose a rule.
- **Belongs to the animal with its head stage as mounted**: it holds as long as the head stage is not remounted
  and the model is the same (canonical models of the same head stage agree up to noise). Its header names the
  model (hash) and the marks file. Reuse for another recording checks that the models agree (LED positions within
  a tolerance, as `tracker.model_transform`) and converts if the other model is in another coordinate system.
- Stored: the points in model coordinates with number of views and residuals, R, t, the rule.

### Using them

- `TrackingResult` gets no new columns. A function (`frames.apply(result, world=None, anatomy=None)`) returns
  the poses as object (anatomical) → world (gravity), and positions of any stored point per frame.
- `matlab_export` takes both files: the world transformation becomes the xy-plane of the MTT file
  (`xyplane.R, T, Rinv, Tinv, p, markpts`), so that MATLAB code that uses `rotate_to_xyplane` keeps working.
- A result records which world and anatomy file it was last viewed with only as a GUI setting, not in the result
  files: the poses do not depend on them.

## Correcting poses

Three levels, cheapest first.

1. **Choose among candidates.** Ambiguous frames already come with their alternative poses
   (`_poses_candidates.csv`). The frame panel lists them with their scores; the views show them; one key picks one,
   another rejects the frame (no pose).
2. **Mark LEDs.** Tool "mark LEDs": click a blob (snaps to its centre; hold a key for a free position) and give it
   its LED: by clicking the projected LED it belongs to, by the LED's number key, or "next LED" in model order. A
   wrong assignment is changed by dragging the label to another blob. The pose is solved from all marked LED
   views of the frame as soon as they suffice (several cameras: ≥ 3 different LEDs not on a line and ≥ 6 views
   in total; shown as a counter), with the rms and the per view errors displayed at once. The remaining LEDs are
   then matched automatically to the blobs near their projection, as the tracker does, so that a few marks are
   enough.
3. **Track again around corrections.** Corrected frames become known poses; the frames between and around them
   (a chosen range, or "until the next good frame") are tracked again with these as anchors (`tracker.track`
   with known poses), in the background, with the result shown as a preview to accept or discard.

Storage, again as source data, next to the poses:

```
PREFIX_corrections.csv    fridx  action  camera  led  x  y
                          action: led (a marked LED view), candidate (choose alternative k), reject (no pose)
```

- A frame with a correction gets the new status `manual` (4), or `failed` if rejected, and its quality columns are
  computed as for every pose.
- `python -m multitrackpy.apply_corrections PREFIX_poses.csv` does the same without the GUI. Tracking again
  (also `replace_model`) applies the corrections file if it is there, so corrections survive.
- The header of the pose files names the corrections file (relative, same folder) with its hash: a pose table
  says which corrections went into it.

## Other markings (later)

The same mark sets carry what MATLAB multitrack has besides the xy-plane:

- **Screens and other rectangles** (`rec` in MTT files): a `world` template with four corners; rule "rectangle"
  fits a plane and a rectangle. Basis for gaze-on-screen analyses.
- **Object locations** (`objectLocations`): a `world` set of free points with names.
- **Regions**: polygons on the ground plane (arena outline, shelters), from points of a `world` set.
- **Moving things**: `frame` sets.

New kinds of marking should need a template (names + rule) and at most a new rule function, not new GUI code.

## Structure of the code

```
multitrackpy/
  marks.py           mark sets and clicks: data classes, reading and writing PREFIX_marks.*
  triangulate.py     rays of clicks -> points (world: calibration coordinates; object: model coordinates), residuals
  frames.py          plane fit, rules (horizontal_plane, eyes_nose, three_points, rectangle), world / anatomy files,
                     apply() to results
  corrections.py     corrections file, pose from marked LED views, applying corrections to a result
  apply_corrections.py   command line
  gui/
    app.py           main(), QApplication, command line
    session.py       the open result: files, rig, frame map, undo stack, what is modified
    video.py         frame source: svidreader readers in worker threads, cache, cancellation
    mainwindow.py    MDI area, docks, menus, actions, settings
    videoview.py     one camera: image, overlays, mouse tools
    view3d.py        3d scene
    timeline.py      status strip, plots, navigation
    panels.py        mark sets, frame information, coordinate systems
    tools.py         navigate, mark points, mark LEDs (what a click does)
    templates.py     list of mark set templates for the menus
```

Notes on parts that need care:

- **Video reading is slow** (network share, about 100 frames/s in total over all cameras, ccv files of 1 TB). One
  reader thread per video, a cache of decoded frames around the current frame, requests that are outdated by
  further scrubbing are dropped, and the timeline can be scrubbed with only overlays updating until frames arrive.
- **Blobs for display** are read per frame, in video pixels, directly from the detections; the undistortion of all
  blobs that `ObservationSource` does (minutes) is only started when something is tracked again.
- **Long recordings**: the pose table (700 000 rows) is in memory as arrays; plots are downsampled by pyqtgraph;
  the 3d trajectory is decimated.
- **Undo/redo** for every change (`QUndoStack`); files are written on "save" only; the title shows unsaved
  changes; closing asks.
- **Settings per computer** (window arrangement, levels, last files) in `QSettings`, never in result files.

## Tests

- Core modules: synthetic tests as in `tests/test_synthetic.py` (known plane, known anatomical points, clicks made
  by projecting them with noise; corrections on a synthetic recording). No display needed.
- GUI: a smoke test with Qt's offscreen platform (open a synthetic result, step frames, place marks through the
  tool functions, save, reload), in its own file that is skipped without the extra.
- By hand on the reference recording, per milestone.

## Milestones

Each one is usable and can be released on its own.

| | Content | Result |
|---|---|---|
| **0** | Core without GUI: `marks.py`, `triangulate.py`, `frames.py` (horizontal plane, eyes and nose), file formats, `frames.apply`, tests. | Formats and math are fixed and tested before any GUI depends on them. |
| **1** | Viewer: open a result, MDI video views with overlays, 3d view, timeline, navigation. Read only. | Checking of results. |
| **2** | Marking: tool, mark set dock, epipolar lines, residuals, undo, files. Template "horizontal plane", world file, grid and axes in the views. | Gravity based world system. |
| **3** | `object` sets, template "eyes and nose", anatomy file, reuse for other recordings. `matlab_export` with world and anatomy. | Anatomical system; MTT files with xy-plane. |
| **4** | Corrections: candidates, marking LEDs, solving, `corrections.py`, status `manual`, tracking again around corrections, `apply_corrections`. | Correction of poses. |
| **5** | Rectangles / screens, object locations, regions, `frame` sets; opening a recording without poses. | Parity with the markings of MATLAB multitrack. |

The order puts the two regular tasks (2, 3) before correction (4), because they are needed for every recording,
and because correction is the largest part. If correction is more urgent, 4 can come directly after 1.

## Decisions

1. **Where coordinate systems live.** Proposed: separate world and anatomy files, applied when reading and
   exporting; poses and model stay as tracked. Alternative: write them into the result (model in anatomical
   coordinates through `replace_model`, poses in world coordinates). The alternative makes every file directly
   usable, but changes results whenever a mark is improved, and mixes calibrations.
2. **Rule of the world system.** z up or down? Origin and x from marked points, with which defaults? The MATLAB
   `zeroplane` function that defines the current convention was not found in `bboanalysis_m`; if MTT files are to
   stay compatible, its convention should be taken over. (`+xyplane/fromOrientableObject3d.m` uses "up is
   negative z".)
3. **Rule of the anatomical system.** Proposed x forward, y right, z down, origin between the eyes. Is there an
   established convention in the lab's analyses (e.g. in the gaze code)?
4. **Marks per recording or per subject.** Proposed: the clicks are stored with the recording they were made in,
   the derived world / anatomy files are stored where they are shared. Alternative: one marks file per
   calibration and per animal.
5. **Order of milestones**: regular tasks before correction, as above?
6. **Status `manual`**: a new status value changes the pose table format slightly (readers that only know 0-3).
   Alternative: keep `ok` and add a flag bit.
