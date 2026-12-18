# Plan: multitrackpy GUI

Status: plan with the decisions of 2026-12-15. Implemented:

- the part without Qt: points from clicks (`triangulate.py`), coordinate systems (`frames.py`,
  `transformations.py`), marked objects and their files (`markedobjects.py`), what is drawn (`scene.py`), with
  `tests/test_frames.py`;
- the viewer and the scene list (`multitrackpy/gui/`, `tests/test_gui.py`): opening a result, video views with
  blobs and projections, scene list with display icons, timeline with the angles of the head, navigation. The views are
  docks in an area of their own (`gui/docks.py`), as in bob2, instead of the MDI subwindows described below. What the
  3d view (`gui/view3d.py`) draws is tested off-screen; it works on a real display, but **dragging it out of the window
  and back, and the frames that docks get outside of it, are still to be checked there**;
- marking (`gui/panels/marking.py`, logic in `session/marking.py`): new objects (points, xy plane, anatomy with the pitch
  offset), marking tool (left click sets the selected point, right click removes a click), rays of the other
  clicks of a point in all views (for points on the tracked object also from other frames, through the poses),
  table of points with views and errors, undo, saving, question before closing with unsaved changes;
- correction (`corrections.py`, `apply_corrections.py`, `gui/panels/correcting.py`, `tests/test_corrections.py`);
- dragging clicks, lens, import of objects, removing objects and points, redo, dragging over the icons of the scene
  list, settings per computer (window, views, last results), picking in 3d;
- locating files that are not at their recorded place (`locations.py`), view from a camera in 3d;
- playing (`gui/player.py`), range and gamma per video (`gui/tone.py`), averages of many frames (`gui/average.py`),
  rectangles (`frames.fit_rectangle`);
- curves, panels, kinds of objects, things in the scene and tracking methods as one file each (`plugins.py`,
  `tests/test_extensions.py`; see "Adding something with a file" in the README).

Not yet: nudging clicks with keys, meshes, regions, opening a recording without poses.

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
| `tracking_leds` | system of the object model | the LEDs (canonical rule of `objectmodel.py`) |
| `xyplane` | gravity based: z up | a marked xy plane |
| `anat` | head of the animal: x forward, y left, z up | marked eyes and nose |

| Transformation | Time | Found by | File |
|---|---|---|---|
| `tracking_leds` → `camera_system` | dynamic (per frame) | tracking | `PREFIX_transformation_tracking_leds_to_camera_system.yml` (+ `.csv`) |
| `camera_system` → `xyplane` | fixed | a rule, applied to the object `xyplane` | `PREFIX_transformation_camera_system_to_xyplane.yml` |
| `tracking_leds` → `anat` | fixed | a rule, applied to the object `anatomy` | `PREFIX_transformation_tracking_leds_to_anat.yml` |

- **Objects and transformations are separate files** (`naming.py`): `PREFIX_object_NAME.yml` holds points and
  nothing else, `PREFIX_transformation_FROM_to_TO.yml` holds a transformation and names what it was made from.
  The LEDs are `PREFIX_object_leds.yml`; the poses hold no copy of them.
- `transformations.chain` gives the transformation between any two of the four systems, per frame where needed.
- The job of **tracking** is to find the LEDs in `tracking_leds` and the transformation `tracking_leds` → `camera_system`.
- The job of the **GUI** is to let the user mark objects in either of these two systems.
- **Nothing is stored in `xyplane` or `anat`.** These two depend on rules and manual adjustment and can change
  without any click changing. Marked points are stored in the system they were marked in; `xyplane` and `anat`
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

Start: `multitrackpy-gui [RESULT]` or `python -m multitrackpy.gui`.

To check first, because it is the least certain part: a VTK render window inside an MDI subwindow (several of
them, resized, maximized, closed and reopened) on the lab's Linux and Windows computers.

## What is opened

A **result**: `PREFIX_transformation_tracking_leds_to_camera_system.yml` (any other file with the same prefix is
accepted, too). From it the program finds the calibration, the videos, the detections, the frame map, and all
objects `PREFIX_object_*.yml` and transformations `PREFIX_transformation_*.yml`, also after the text files were
moved. What is not found is asked for once and remembered per computer (not in the result files).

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
|                |  +-----------+ +-----------+                            |  xyplane, anat  |
+----------------+---------------------------------------------------------+-----------------+
| Timeline: status strip | score / rms / jump plot | clicks and corrections | zoom, range      |
+--------------------------------------------------------------------------------------------+
```

- **Views** (docks in an area of their own): one per camera video and a 3d view. The menu "Views" has a checkable entry
  for each that shows and hides it, and tiles them; the arrangement is remembered if that is chosen there.
- **Docks**: scene list with properties (left), frame information (right), timeline (bottom).
- One **current frame index** (`fridx`) for all views. Each camera view shows the frame of its video that belongs
  to it (frame map: offsets or frame times).

### Video view

- Image with zoom (wheel, at the cursor) and pan; "fit", "1:1", "follow the object".
- Range (lower and upper limit) and gamma per video (the same in all views of a camera), with "auto" and "use for all videos".
- Overlays, each switchable:
  - detected blobs,
  - projected LEDs of the current pose with names, coloured by match, with the line to their blob,
  - the alternative poses of an ambiguous frame,
  - the clicks of the marked objects, with the line to their solved point projected back (the error of the click),
  - the epipolar line of the point that is being marked, from the views where it is already clicked,
  - everything whose "video" icon is on in the scene list (objects, trajectories, coordinate systems, see
    below), projected with the calibration,
  - a 3d model (mesh) projected into the image, if one is loaded and placed.
- Pixel position and value under the cursor in the status bar.

### 3d view

- **Base coordinate system**: selectable per 3d view among all coordinate systems that are known
  (`camera_system`, `xyplane`, `tracking_leds`, `anat`). The scene is drawn in it, with ticks in calibration units.
  `xyplane` is what users will mostly want (z up); with `tracking_leds` or `anat` as base, the head stands still and
  the room moves around it. A system that is not defined yet (no xy plane, no anatomy) cannot be chosen.
- **Content**: chosen in the scene list (next section). Everything is converted into the base system through the
  chain of transformations, per frame where a dynamic one is involved.
- Trajectories take a range: everything, or a window around the current frame (e.g. ± 2 s).
- Orbit, pan, zoom; "view from camera N"; "centre on object".
- Picking: clicking a trajectory point jumps to its frame; clicking a marked point selects it.

### Scene list: what is shown where

The left dock, in the manner of the object list (outliner) of Blender: one row per thing that can be shown, with
its name on the left and small toggle icons on the right that say where it is displayed.

```
Scene                                   3d   video
v Objects
    leds                                 o     o      point icon: the object at the current frame
      trajectory                         o     .      (child row: its trajectory)
    xyplane                              o     o
    anatomy                              o     .
      trajectory                         .     .
    target                               o     o
      trajectory                         o     o
v Coordinate systems
    camera_system                        .     .      axes icon: three axes, red green blue for x y z
    xyplane                              o     o
    tracking_leds                        o     .
      origin trajectory                  .     .
    anat                                 o     o
      origin trajectory                  o     .
v Cameras
    positions                            o     -
    fields of view                       .     -
```

- **Two icons per row**: shown in the 3d views, and projected into the videos. Clicking toggles; dragging down a
  column toggles several rows, as in Blender. The icon of a group row switches all rows below it.
- **Rows**
  - *Objects*: every object of the result. The LEDs are one of them (see "Marked objects"); marked objects
    follow. Shown as points with names; LEDs with their struts; an `xyplane` as a semitransparent
    area with its points as corners (three points: completed to a parallelogram), in the plane fitted to them.
  - *Trajectory* (child row of an object): lines through the positions of its points over time, decimated,
    coloured by time or status. Only where the object moves in the base system: a fixed object in `tracking_leds`
    has a trajectory in `xyplane`, an object fixed in `camera_system` has none there.
  - *Coordinate systems*: three axes from the origin, red, green, blue for x, y, z, with the name.
  - *Origin trajectory* (child row of a coordinate system): e.g. the origin of `anat` in `xyplane` is the path of
    the head.
  - *Cameras*: a special case, not an object with points. Two rows, switchable separately: **positions** (a
    marker with the camera number and its viewing direction) and **fields of view** (the viewing pyramid of each
    camera, semitransparent, cut off at a chosen distance or at the xy plane). No projection into the videos.
- Selecting a row shows its properties below the list (colour, size, range of the trajectory; for marked objects
  the points with their views and errors, and the tools to mark). Rows of things that are not defined yet (no xy
  plane: no `xyplane`) are greyed out.
- The toggles apply to all 3d views and all video views. If different views should show different content, this
  becomes a setting per view later; the list stays the same.

### Timeline

- Strip with the status of every frame (failed, ok, resolved, ambiguous, manual), downsampled to the width.
- Plots of quality columns and the jump flag; ticks where clicks and corrections are.
- Navigation: step 1 / 10 / 100, play, jump to the next / previous frame that is failed, ambiguous, flagged as
  jump, below a score, or corrected. Keys for all of these.

## Marked objects

An object is a set of named points in a coordinate system. The **LEDs are an object like any other**: fixed in
time, in `tracking_leds` (which they define), only found by tracking instead of by clicks. They are stored as
`PREFIX_object_leds.yml`, in the same format as marked objects (kind `leds`, no marks table, struts in addition),
and everything that lists, shows or reads objects treats them the same way.

A marked object is created by the user, who says

- its **name**,
- the **coordinate system** it lives in: `camera_system` or `tracking_leds`,
- whether it is **fixed in time or dynamic**,
- optionally a **kind** that gives it predefined points and says which coordinate system is made from it.

A **click** is: *point NAME, seen by camera C at frame F, at pixel (x, y)*. How clicks become points:

| | fixed | dynamic |
|---|---|---|
| `camera_system` | One position per point, from the rays of all its clicks. The frames do not matter, so the views can be taken at different times. *xy plane, arena, screens.* | One position per point and frame, from the clicks of that frame. *A manually tracked target.* |
| `tracking_leds` | One position per point: every click's ray is brought into `tracking_leds` with the pose of its frame, and all of them are solved together. Clicks from many frames and cameras add up, and average the pose noise. *Anatomical features, parts of the implant.* | One position per point and frame, in `tracking_leds`. *Something that moves relative to the head, e.g. a pupil.* |

Points are solved as the point closest to all rays; every click gets back its distance from the reprojected point,
so a wrong click shows as a large error. Clicks at frames without pose are kept but not used for `tracking_leds`.

Kinds that a coordinate system is made from (both fixed in time). The object is the measurement, the
transformation is a rule applied to it and a file of its own, so a rule can change without the object changing:

| Kind | Lives in | Points | Transformation made from it |
|---|---|---|---|
| `xyplane` | `camera_system` | any number ≥ 3, not on a line | `camera_system` → `xyplane`: z is the normal of the plane fitted to all points, by the right-hand rule over the points in their order (counterclockwise as seen from above: up); the origin is the first point; x points from the first to the second point; y = z × x. |
| `anatomy` | `tracking_leds` | `eye_left`, `eye_right`, `nose`; further points as needed | `tracking_leds` → `anat` (FLU): origin between the eyes; pre-forward from there to the nose; pre-up perpendicular to pre-forward and the line between the eyes; left perpendicular to both; forward and up are pre-forward and pre-up turned around left by the pitch offset. |

**Pitch offset** of `anat`: asked for directly when an `anatomy` object is created, with the options

| Choice | Offset |
|---|---|
| none | 0° |
| rat | 30° |
| mouse | 40° |
| custom | an angle to enter |

A positive value pitches the anatomical axes up: forward then points above the line from the eyes to the nose.
The choice and the angle belong to the transformation, not to the points, and are stored in
`PREFIX_transformation_tracking_leds_to_anat.yml` (`rule: {pitch_offset: rat, pitch_offset_deg: 30.0}`). They can
be changed later in the properties of `anat`; only the transformation file is written again, and everything drawn
from it follows at once.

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

All files of a result share its prefix and folder. The yml file is the main file and refers to its tables:

```
PREFIX_object_NAME.yml          name, kind, coordinate_system, time (fixed / dynamic), unit, point_names,
                                points (fixed objects: coords, n_views, errors)
PREFIX_object_NAME_marks.csv    the clicks:  point  fridx  camera  x  y  used  pixel_error
PREFIX_object_NAME_points.csv   dynamic objects only:  fridx  point  x  y  z  n_views  pixel_error

PREFIX_transformation_FROM_to_TO.yml    from, to, time; fixed: R, t, rule, made_from (the object);
                                        dynamic (the poses): its tables, columns, options, sources
```

- Objects hold no transformation, transformations hold no points. A transformation names the object it was made
  from in `made_from` and in its header (`./PREFIX_object_NAME.yml`, hash), so it is outdated when the object
  changes, and `check_header` says so.
- Header of an object: the calibration (hash), the marks table, and for objects in `tracking_leds` the pose table
  (hash): such an object is outdated when the poses change.
- Names of objects and coordinate systems are part of file names: no spaces, and not `object`, `transformation` or
  `to` between underscores.
- Files of versions before 3.0 (`PREFIX_model.yml`, `PREFIX_poses.*`) are not read.

Using an object of another result (the xy plane of the same calibration, the anatomy of the same animal and head
stage) is "import object". It takes over the solved positions (`given` in the object file, with the file they are
from), not the clicks: those belong to the frames, and for `tracking_leds` to the poses, of the other recording.
Points that are clicked in this recording get their position from these clicks instead. Objects in `camera_system`
need the same calibration (hash); for `tracking_leds` the object models have to fit. If they are not identical, the user
chooses: positions are converted by the rigid alignment, or the recording is tracked again with the other object model
(`replace_model` in a process of its own, into a temporary folder; the session takes the result over, unsaved).

## Correcting poses

1. **Choose among candidates.** Ambiguous frames come with their alternative poses. The frame panel lists them,
   the views show them, one key picks one, another rejects the frame (no pose).
2. **Mark LEDs.** Tool "mark LEDs": click a blob (snaps to its centre; a key gives a free position) and give it
   its LED: by clicking the projected LED it belongs to, by the LED's number key, or "next LED". The pose is solved
   from all marked LED views of the frame as soon as they suffice, with rms and errors shown at once. The remaining
   LEDs are then matched to the blobs near their projection, as the tracker does, so that a few marks are enough.
3. **Track again around corrections.** Corrected frames become known poses; a chosen range around them is tracked
   again with these as anchors, in the background. The result is shown in all views at once; undo discards it, and
   nothing is written before saving.

Storage, as source data next to the poses:

```
PREFIX_corrections.csv    fridx  action  camera  led  x  y  pose_x ... pose_rz
                          action: led (a marked LED view), pose (a chosen candidate), reject (no pose)
```

The chosen pose itself is stored, not the number of the candidate, which can be another one after tracking again.
With another object model, poses are converted and marks follow their LED (names depend on the order of the LEDs).
Poses found by tracking around a correction are part of the poses, not of the corrections file.

- A corrected frame gets the status `manual` (4; already in `results.py`), or `failed` if rejected.
- `python -m multitrackpy.apply_corrections RESULT` does the same without the GUI. Tracking again
  (also `replace_model`) applies the corrections file if it is there, so corrections survive.
- The header of the pose files names the corrections file (`./`, hash).

## Further markings

With the same objects, by further kinds or plain points: screens and other rectangles (four corners, kind
`rectangle`; done), object locations (plain fixed points), regions on the xy plane (polygon from points), moving things
(dynamic objects). A new kind is a file in `kinds/` with its point names and, if it defines a coordinate system, its
rule; it needs no new GUI code.

## Structure of the code

```
multitrackpy/
  triangulate.py     clicks -> points, in camera_system or in tracking_leds
  frames.py          plane fit, coordinate systems from points, applying transformations to poses
  markedobjects.py   objects, clicks, solving, files
  transformations.py transformations and their files, chains of them
  kinds/             * points, xyplane, anatomy, rectangle: what an object is meant for, and what follows from it
  corrections.py     corrections file, pose from marked LED views, applying corrections to a result
  apply_corrections.py   command line
  sources.py         the files that a result was made from
  locations.py       where they are on this computer
  scene.py           coordinate systems and how they move, projection
  things/            * objects, coordinate systems, their trajectories, cameras: what can be shown, as geometry
  plugins.py         finds the files of the folders with a *
  session/           the open result: marking, correcting, tracking again with other LEDs, undo, saving
  gui/
    app.py           main(), QApplication, command line
    mainwindow.py    arranges views and panels; opening, saving, undo, navigation, playing
    workspace.py     what panels, views and playback have in common: current frame, tool, base coordinate system
    display.py       which things are shown where, colours
    docks.py         docks, and the area with the views
    videoview.py     one camera: image and overlays; passes the mouse to the tool
    overlay.py       what is drawn over a video
    view3d.py        3d scene (PyVista)
    video.py         frame source: svidreader readers in worker threads, cache, cancellation
    reading.py       which images are read: current frame, next ones of the player, averages
    player.py, average.py, tone.py, retracking.py, memory.py, widgets.py, benchmark.py
    panels/          * scene list, marking, correction, frame, timeline: dock, menu entries and tool of each
    curves/          * what the timeline can plot
```

Panels do not know each other; they share the workspace, and follow its signals.

Parts that need care:

- **Video reading is slow** (network share, about 100 frames/s in total, ccv files of 1 TB), but this is
  mostly waiting: several reader threads per video, which read ahead while playing, a cache around the current frame,
  outdated requests are dropped. Drawing runs in a single thread, so what is drawn is moved from frame to frame, not
  made anew (`gui/overlay.py`, `View3D._draw`).
- **Blobs for display** are read per frame, in video pixels, directly from the detections; undistorting all blobs
  (minutes) only starts when something is tracked again.
- **Long recordings**: the pose table (700 000 rows) is in memory as arrays; plots and the 3d trajectory are
  downsampled.
- **Undo/redo** for every change; files are written on "save" only; closing with unsaved changes asks.
- **Settings per computer** (last files; window arrangement, range and gamma as options) in `QSettings`, never in result files.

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
| Viewer | open a result, MDI video views with overlays, 3d view, timeline, navigation | done; 3d view to be checked on a real display |
| Scene list | list with display icons, base coordinate system, objects / trajectories / coordinate systems in 3d and projected into the videos, cameras (positions, fields of view) | done |
| Marking | tool, objects dock, epipolar lines, errors, undo, saving; kinds `xyplane` and `anatomy` (with the pitch offset dialog); dynamic objects; import of objects | done |
| Correction | candidates, marking LEDs, solving, `corrections.py`, tracking again around corrections | done |
| Further markings | rectangles / screens (done), regions, meshes; opening a recording without poses | marking |

## Open points

1. Origin of `xyplane`: taken as the first clicked point, projected onto the fitted plane.
2. The transformations between any two coordinate systems (chains, per frame) are needed by the 3d view and the
   projections. Until the general framework exists, a small function in the core does this for the four systems
   here.

Not planned: export of `xyplane` and `anat` to MATLAB. Whoever needs them works in Python, or through thin MATLAB
wrappers around it. (`matlab_export` of the poses stays as it is.)
