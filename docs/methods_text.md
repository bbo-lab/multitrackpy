# Methods text for publications

Two versions of a methods section for work that uses multitrackpy, written in the style of Nature journals. Square
brackets mark what has to be filled in. All numbers are the defaults of multitrackpy 2.0.0
(`get_default_detection_opts`, `get_default_model_opts`, `get_default_pose_opts`, `get_default_tracking_opts`);
adjust those that were changed for a study. Lengths without a unit are in the units of the calibration.

## Short version

For the main Methods of a biological paper.

**Head tracking.** Head position and orientation were tracked from [N] infrared LEDs mounted on a head stage and
filmed by [4] calibrated cameras at [200] Hz, using multitrackpy (v2.0.0; https://github.com/bbo-lab/multitrackpy).
In brief, LEDs were detected as bright spots in each camera image. The three-dimensional arrangement of the LEDs on
the head stage was determined automatically from the recording. For each frame, the rigid-body pose of this
arrangement was then fitted directly to the detected spots of all cameras, which tolerates LEDs that are occluded
or that merge in an image. Frames in which two clearly different poses explained the images similarly well were
resolved from neighbouring frames or excluded. Details are given in the Supplementary Methods.

## Detailed version

For a methods paper, or the Supplementary Methods of a biological paper.

**Camera calibration and coordinates.** Cameras were calibrated with ChArUco boards using calibcam [version,
reference], which yields intrinsic parameters, lens distortion and the pose of each camera in a common coordinate
system. All lengths below are in the units of the calibration ([cm]). Image positions were corrected for the
read-out offset of the sensor and for lens distortion, and expressed in an undistorted pinhole image of the
respective camera, so that pixel thresholds keep their meaning.

**LED detection.** Each camera frame was reduced to a list of bright spots ("blobs"). Frames with more than 20,000
pixels above a brightness of 80 [grey values] were discarded as overexposed. Images were smoothed with a Gaussian
(σ = 1 pixel), and the local background, for example glow on fur and implant, was estimated with a wider Gaussian
(σ = 8 pixels) and subtracted. Connected regions of pixels at least 30 above background were candidate blobs. Local
brightness maxima within a 5 × 5 pixel neighbourhood, with a brightness of at least 80 and at least 45 above
background, were taken as peaks. Regions with several peaks were split by assigning each pixel to its nearest peak.
The blob position was the background-subtracted, intensity-weighted centroid, and at most the 24 brightest blobs per
frame were kept. Detections were stored, so that all later steps ran without reading the videos again.

**Object model.** The positions of the LEDs on the head stage were determined from up to 3,000 frames spread evenly
over the recording. First, blobs that were unlikely to contain several LEDs (a single peak, and an area below 1.7
times the median blob area of the frame) were triangulated wherever the viewing rays of at least three cameras
passed within 0.1 of each other. Points that kept their mutual distances across frames formed an initial, usually
incomplete, rigid model. Second, the pose of this model was solved in each frame as described below. With known
poses, every blob defines a ray in head-stage coordinates, and light sources fixed to the head appear where rays of
many frames intersect (at least 10% of the solved frames). This step was repeated once with the completed set of
points, which also recovers LEDs that are rarely seen in isolation. Finally, the LEDs were selected from all
head-fixed light sources by their arrangement: three straight struts that meet in a common hub. The model was
brought into a canonical coordinate system defined by the strut ends, which makes models reproducible across
recordings.

**Pose estimation.** Poses were estimated independently for each frame. To generate hypotheses, the rays of all
blobs of every pair of cameras were intersected (closest approach below 0.15), and the resulting points were
clustered (0.2), keeping up to 20 points supported by the most cameras. Every triple of points whose pairwise
distances matched those of a non-collinear triple of model LEDs within 0.15 gave a pose hypothesis by rigid
alignment. Up to 3,000 hypotheses were ranked by the number of model LEDs they placed on a triangulated point, and
the six best distinct ones were refined. The pose of the preceding frame, if unambiguous and at most five frames
old, served as an additional hypothesis.

Each hypothesis was refined by damped Gauss–Newton minimization of the reprojection error over the six pose
parameters, directly on the blobs of all cameras. In every iteration, each projected LED was assigned to its nearest
blob within 3 pixels (8 pixels in the first three iterations). LEDs that are close in an image merge into one blob.
Therefore, several LEDs were allowed to share a blob if they projected within its radius plus 1.5 pixels; in that
case the mean of their projections was fitted to the blob centre. A pose was scored by the sum, over matched blobs,
of 1 − (r / 3 pixels)², where r is the reprojection error, with LEDs in shared blobs counted half. A pose was
accepted if it matched at least four LEDs, at least three of them in two or more cameras, with at least seven LED
views in total, a root-mean-square reprojection error of at most 2 pixels and a score of at least 12.

**Ambiguous frames.** When only part of the head stage is visible, different poses can explain a frame. A frame was
marked ambiguous if a second accepted pose, displacing at least one LED by more than 1.0, reached at least 85% of
the best score; up to three candidates were kept. Ambiguous frames were resolved after tracking, in a forward and a
backward pass, by choosing the candidate that continued the nearest decided frame within 100 frames. This required
that its largest LED displacement stayed below 0.3 + 0.3 per frame of distance, and that every other candidate
exceeded this limit or was at least three times further away. Frames that remained undecided were excluded. Poses
that deviated from both neighbouring frames by more than this limit were flagged.

**Output and code availability.** For each frame, the method returns rotation R and translation t of the head
stage, with X_world = R x_model + t, together with the number of matched LEDs and LED views, the reprojection error
and the score. multitrackpy is written in Python (NumPy, SciPy) and is available at
https://github.com/bbo-lab/multitrackpy under the GPL-3.0-or-later licence.

## Before use

 * **No accuracy figures.** The text makes no statement about tracking accuracy or the fraction of frames solved.
   A methods paper needs one, for example the distribution of the reprojection error and a comparison with the
   MATLAB tracking.
 * **Left out:** the legacy method (`--method legacy`), replacing the object model, and the interpolation of LED
   coordinates between camera frames for cameras with separate frame times (`--time_files`). If time files were
   used, add a sentence on the interpolation.
 * **Described from the summaries in the code, not line by line:** how the initial rigid point set is assembled
   over frames (`objectmodel.build_rigid_points`), and how the three struts are chosen among the head-fixed points
   (`objectmodel.finalize_model`). The numbers given for them are the defaults; check the wording for a methods
   paper.
 * **"Damped Gauss–Newton"** is deliberate: the damping factor is fixed, so it is not a full Levenberg–Marquardt
   scheme.
