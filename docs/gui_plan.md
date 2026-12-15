# Plan: multitrackpy GUI

Status: plan with the decisions of 2026-12-15. Implemented so far (branch `gui`) is the part without Qt: points
from clicks (`triangulate.py`), coordinate systems (`frames.py`), marked objects and their files
(`markedobjects.py`), with `tests/test_frames.py`. Nothing of the GUI itself exists yet.

## Purpose

A desktop program to

1. **check** a tracking result against the videos,
2. **correct** frames by marking LEDs by hand,
3. **mark objects** in the videos. Regular tasks:
   - points on the arena floor (or any other horizontal plane), for a gravity based coordinate system in place of
     the one of the calibration;
   - eyes and nose of the animal (or other anatomical features), for an anatomical coordinate system in place of
     the one of the LEDs.

It lives in this repository as `multitrackpy.gui`, installed with `pip install bbo-multitrackpy[gui]`.

## Terms: coordinate systems and transformations

multitrackpy is one part of a larger picture, in which data are *objects in a coordinate system* and
*transformations between coordinate systems*. (A general framework for this is planned separately; the files here
are written so that it can read them.)

| Coordinate system | What | Defined by |
|---|---|---|
| `camera_system` | system of the calibration (camera 0) | calibcam |
| `head_led` | system of the object model | the LEDs (canonical rule of `objectmodel.py`) |
| `world` | gravity based: z up | a marked xy plane |
| `anat` | head of the animal: x forward, y left, z up | marked eyes and nose |

| Transformation | Time | Found by | File |
|---|---|---|---|
| `head_led` → `camera_system` | dynamic (per frame) | tracking | `PREFIX_poses.yml` (+ `.csv`) |
| `camera_system` → `world` | fixed | marking an xy plane | `PREFIX_object_xyplane.yml` |
| `head_led` → `anat` | fixed | marking eyes and nose | `PREFIX_object_anatomy.yml` |

- The job of **tracking** is to find the LEDs in `head_led` and the transformation `head_led` → `camera_system`.
- The job of the **GUI** is to let the user mark objects in either of these two systems.
- **Nothing is stored in `world` or `anat`.** These two depend on rules and manual adjustment and can change
  without any click changing. Marked points are stored in the system they were marked in; `world` and `anat`
  exist only as transformations.

## Principles

- **The GUI holds no logic of its own.** Everything that computes is a function of the core package, testable
  without a display and usable from scripts. The GUI collects clicks and shows results.
- **Imports go one way.** Nothing outside `multitrackpy/gui/` imports Qt, VTK or the GUI.
- **What the user clicks is source data**, stored in pixels as clicked. Everything derived can be computed again
  from it, also after tracking again.
- **Recordings are read only.** Everything derived is stored around the object model and the pose files, moves
  together with them, and names them relative to their folder (`./name`).
- **Files follow the existing rules**: tab separated tables and yml, comment header with sources.

## Technology

| | Choice | Reason |
|---|---|---|
| Toolkit | PySide6 | As bob2; installed in the `bbo` environment. |
| Video views, plots | pyqtgraph | As bob2; installed. Fast image display, zoom/pan, overlays, large line plots. |
| 3d view | PyVista (VTK) with `pyvistaqt` | Axes with ticks and units, picking, meshes (scanned models), labels. |
| Videos | svidreader | As everywhere in multitrackpy. |

```toml
[project.optional-dependencies]
gui = ["PySide6>=6.6,<7", "pyqtgraph>=0.13.7,<0.15", "pyvista", "pyvistaqt"]

[project.gui-scripts]
multitrackpy-gui = "multitrackpy.gui.app:main"
```

Start: `multitrackpy-gui [PREFIX_poses.yml]` or `python -m multitrackpy.gui`.

To check first, because it is the least certain part: a VTK render window inside an MDI subwindow (several of
them, resized, maximized, closed and reopened) on the lab's Linux and Windows computers.

## What is opened

A **result**: `PREFIX_poses.yml` (the csv is accepted, too). From it the program finds the model, the calibration,
the videos, the detections, the frame map and the marked objects `PREFIX_object_*.yml`, also after the text files
were moved. What is not found is asked for once and remembered per computer (not in the result files).

| Missing | Effect |
|---|---|
| Videos | Views show blobs and overlays on an empty canvas of the sensor size. No marking of anatomy. |
| Detections | No blobs, no snapping to blobs, no tracking again. Manual poses still work. |
| Poses (new recording) | Later: open calibration + videos alone, to mark objects in `camera_system`. |

## Window layout

```
+--------------------------------------------------------------------------------------------+
| Menu / toolbar: open, save, undo, redo | tool: navigate, mark LEDs, mark points | frame: 1234 |
+----------------+---------------------------------------------------------+-----------------+
| Objects        |  MDI area                                               | Frame           |
|  xyplane       |  +-----------+ +-----------+ +-----------+              |  status, flags  |
|   p0 p1 p2 ... |  | cam 1     | | cam 2     | | 3d        |              |  score, rms     |
|  anatomy       |  |           | |           | |           |              |  LEDs x cameras |
|   eye_left ... |  +-----------+ +-----------+ +-----------+              |  candidates     |
|  target        |  +-----------+ +-----------+                            |                 |
|   center       |  | cam 3     | | cam 4     |                            | Systems         |
|                |  +-----------+ +-----------+                            |  world, anat    |
+----------------+---------------------------------------------------------+-----------------+
| Timeline: status strip | score / rms / jump plot | clicks and corrections | zoom, range      |
+--------------------------------------------------------------------------------------------+
```

- **MDI area** (`QMdiArea`): one subwindow per camera video and one (or more) 3d views. Tile, cascade, maximize,
  close and reopen from a "Views" menu; the arrangement is remembered. A second subwindow of the same camera is
  allowed (overview and zoom on the head).
- **Docks**: objects (left), frame and coordinate systems (right), timeline (bottom).
- One **current frame index** (`fridx`) for all views. Each camera view shows the frame of its video that belongs
  to it (frame map: offsets or frame times).

### Video view

- Image with zoom (wheel, at the cursor) and pan; "fit", "1:1", "follow the object".
- Levels and gamma per view, presets "LEDs" (saturated points on a dark image) and "anatomy" (dark range
  stretched).
- Overlays, each switchable:
  - detected blobs,
  - projected LEDs of the current pose with names, coloured by match, with the line to their blob,
  - the alternative poses of an ambiguous frame,
  - the points of all marked objects: clicks, and the solved points projected back (the line between them is the
    error of the click),
  - the epipolar line of the point that is being marked, from the views where it is already clicked,
  - axes of the coordinate systems and a grid of the xy plane,
  - a 3d model (mesh) projected into the image, if one is loaded and placed.
- Pixel position and value under the cursor in the status bar.

### 3d view

- Cameras, LEDs of the current pose with struts, a decimated trajectory (coloured by time or status), the points
  of marked objects, the xy plane as a grid, axis triads of all coordinate systems, meshes.
- Axes with ticks in calibration units; shown in `camera_system` or in `world` (z up), switchable.
- Orbit, pan, zoom; "view from camera N"; "centre on object".
- Picking: clicking a trajectory point jumps to its frame; clicking a marked point selects it.

### Timeline

- Strip with the status of every frame (failed, ok, resolved, ambiguous, manual), downsampled to the width.
- Plots of quality columns and the jump flag; ticks where clicks and corrections are.
- Navigation: step 1 / 10 / 100, play, jump to the next / previous frame that is failed, ambiguous, flagged as
  jump, below a score, or corrected. Keys for all of these.

## Marked objects

A marked object is a set of named points. On creation, the user says

- its **name**,
- the **coordinate system** it lives in: `camera_system` or `head_led`,
- whether it is **fixed in time or dynamic**,
- optionally a **kind** that gives it predefined points and makes it define a coordinate system.

A **click** is: *point NAME, seen by camera C at frame F, at pixel (x, y)*. How clicks become points:

| | fixed | dynamic |
|---|---|---|
| `camera_system` | One position per point, from the rays of all its clicks. The frames do not matter, so the views can be taken at different times. *xy plane, arena, screens.* | One position per point and frame, from the clicks of that frame. *A manually tracked target.* |
| `head_led` | One position per point: every click's ray is brought into `head_led` with the pose of its frame, and all of them are solved together. Clicks from many frames and cameras add up, and average the pose noise. *Anatomical features, parts of the implant.* | One position per point and frame, in `head_led`. *Something that moves relative to the head, e.g. a pupil.* |

Points are solved as the point closest to all rays; every click gets back its distance from the reprojected point,
so a wrong click shows as a large error. Clicks at frames without pose are kept but not used for `head_led`.

Kinds that define a coordinate system (both fixed in time):

| Kind | Lives in | Points | Defines |
|---|---|---|---|
| `xyplane` | `camera_system` | any number ≥ 3, not on a line | `camera_system` → `world`: z is the normal of the plane fitted to all points, pointing up (to the side of the cameras); the origin is the first point; x points from the first to the second point; y = z × x. |
| `anatomy` | `head_led` | `eye_left`, `eye_right`, `nose`; further points as needed | `head_led` → `anat` (FLU): origin between the eyes; pre-forward from there to the nose; pre-up perpendicular to pre-forward and the line between the eyes; left perpendicular to both; forward and up are pre-forward and pre-up turned around left by a species specific offset. |

Open point: the offset is implemented as an angle (`rule: pitch_offset`, rad, positive turns forward towards
pre-up). The exact definition of the species specific factor in the existing analyses still has to be taken over.

### Marking in the GUI

- "New object": name, coordinate system, fixed or dynamic, kind. Then tool "mark points", choose the point in the
  dock (or "next point") and click in a video view. The epipolar lines appear in the other views.
- Drag a click to move it, Delete removes the click under the cursor, a context menu removes the point everywhere.
- Zoom lens under the cursor while a key is held; arrow keys nudge.
- The dock lists per point: number of views and error, and warns below two views or at small angles between the
  rays. For `xyplane`, the distance of each point from the plane; for both kinds, the resulting axes are drawn in
  all views at once, which is the actual check.
- Dynamic objects: "next frame" keeps the tool and the point, so that a target can be clicked through a sequence.

### Files

Next to the pose files, one object per yml file, which is the main file and refers to its tables:

```
PREFIX_object_NAME.yml          name, kind, coordinate_system, time (fixed / dynamic), unit, rule, point_names,
                                points (fixed objects: coords, n_views, errors), transformation (from, to, R, t)
PREFIX_object_NAME_marks.csv    the clicks:  point  fridx  camera  x  y  used  pixel_error
PREFIX_object_NAME_points.csv   dynamic objects only:  fridx  point  x  y  z  n_views  pixel_error
```

- The transformation and the points it comes from are in the same file, because they depend on each other.
- Header: the calibration (hash), the marks table, and for objects in `head_led` the pose table
  (`./PREFIX_poses.csv`, hash): such an object is outdated when the poses change, and `check_header` says so.
- `PREFIX_poses.yml` is the main file of the result. It now has a `transformation` entry (`from: head_led`,
  `to: camera_system`, `time: dynamic`, `table: PREFIX_poses.csv`), and results can be loaded by the yml.

Using an object of another result (the xy plane of the same calibration, the anatomy of the same animal and head
stage) is "import object": it copies the object's files to the current result and solves it there, for `head_led`
after checking that the object models agree.

## Correcting poses

1. **Choose among candidates.** Ambiguous frames come with their alternative poses. The frame panel lists them,
   the views show them, one key picks one, another rejects the frame (no pose).
2. **Mark LEDs.** Tool "mark LEDs": click a blob (snaps to its centre; a key gives a free position) and give it
   its LED: by clicking the projected LED it belongs to, by the LED's number key, or "next LED". The pose is solved
   from all marked LED views of the frame as soon as they suffice, with rms and errors shown at once. The remaining
   LEDs are then matched to the blobs near their projection, as the tracker does, so that a few marks are enough.
3. **Track again around corrections.** Corrected frames become known poses; a chosen range around them is tracked
   again with these as anchors, in the background, with the result as a preview to accept or discard.

Storage, as source data next to the poses:

```
PREFIX_corrections.csv    fridx  action  camera  led  x  y
                          action: led (a marked LED view), candidate (choose alternative k), reject (no pose)
```

- A corrected frame gets the status `manual` (4; already in `results.py`), or `failed` if rejected.
- `python -m multitrackpy.apply_corrections PREFIX_poses.yml` does the same without the GUI. Tracking again
  (also `replace_model`) applies the corrections file if it is there, so corrections survive.
- The header of the pose files names the corrections file (`./`, hash).

## Further markings

With the same objects, by further kinds or plain points: screens and other rectangles (four corners, kind
`rectangle`), object locations (plain fixed points), regions on the xy plane (polygon from points), moving things
(dynamic objects). A new kind needs its point names and a rule function, not new GUI code.

## Structure of the code

```
multitrackpy/
  triangulate.py     clicks -> points, in camera_system or in head_led                              (done)
  frames.py          plane fit, rules of world and anat, applying transformations to poses           (done)
  markedobjects.py   objects, clicks, solving, files                                                 (done)
  corrections.py     corrections file, pose from marked LED views, applying corrections to a result
  apply_corrections.py   command line
  gui/
    app.py           main(), QApplication, command line
    session.py       the open result: files, rig, frame map, objects, undo stack, what is modified
    video.py         frame source: svidreader readers in worker threads, cache, cancellation
    mainwindow.py    MDI area, docks, menus, actions, settings
    videoview.py     one camera: image, overlays, mouse tools
    view3d.py        3d scene (PyVista)
    timeline.py      status strip, plots, navigation
    panels.py        objects, frame information, coordinate systems
    tools.py         navigate, mark points, mark LEDs (what a click does)
```

Parts that need care:

- **Video reading is slow** (network share, about 100 frames/s in total, ccv files of 1 TB): one reader thread per
  video, a cache around the current frame, outdated requests are dropped, overlays update while frames arrive.
- **Blobs for display** are read per frame, in video pixels, directly from the detections; undistorting all blobs
  (minutes) only starts when something is tracked again.
- **Long recordings**: the pose table (700 000 rows) is in memory as arrays; plots and the 3d trajectory are
  downsampled.
- **Undo/redo** for every change; files are written on "save" only; closing with unsaved changes asks.
- **Settings per computer** (window arrangement, levels, last files) in `QSettings`, never in result files.

## Tests

- Core: synthetic tests without display (`tests/test_frames.py`; corrections to follow in the same way).
- GUI: a smoke test with Qt's offscreen platform, in its own file that is skipped without the extra.
- By hand on the reference recording.

## Work packages

No order is implied by the list of tasks above. The dependencies are: everything needs the viewer; marking and
correction are independent of each other.

| Package | Content | Needs |
|---|---|---|
| Core for objects | clicks → points, coordinate systems, object files | done |
| Viewer | open a result, MDI video views with overlays, 3d view, timeline, navigation | – |
| Marking | tool, objects dock, epipolar lines, errors, undo, saving; kinds `xyplane` and `anatomy` with their axes drawn; dynamic objects; import of objects | viewer |
| Correction | candidates, marking LEDs, solving, `corrections.py`, tracking again around corrections | viewer |
| Export | `matlab_export` with `world` and `anat` (xy plane of MTT files, anatomical rotation) | core |
| Further markings | rectangles / screens, regions, meshes; opening a recording without poses | marking |

## Open points

1. The species specific offset of `anat`: exact definition and the values in use.
2. `matlab_export`: which MTT fields `world` and `anat` should fill (`xyplane.R/T/Rinv/Tinv/p/markpts`,
   `objmodel.strut_anat_R`?), and whether MATLAB's convention for the xy plane agrees with z up (the function
   `zeroplane` that defines it was not found in `bboanalysis_m`).
3. Names of the coordinate systems (`camera_system`, `head_led`, `world`, `anat`) are constants in
   `markedobjects.py`; `head_led` assumes that the tracked object is a head.
