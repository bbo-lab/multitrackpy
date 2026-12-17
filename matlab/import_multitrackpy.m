function mt = import_multitrackpy(mt, posefile, opts)
%IMPORT_MULTITRACKPY Import object model, poses, xy plane and anatomical points of multitrackpy into an MTT.
%
%   import_multitrackpy('untracked.mtt', 'PREFIX_poses.mat', struct('out', 'tracked.mtt'))
%       loads the MTT file, imports what the pose file has, and saves the result.
%   mt = import_multitrackpy(mt, 'PREFIX_poses.mat')
%       works on an mt struct (as loaded with mtt_load).
%
%   PREFIX_poses.mat is written by
%       python -m multitrackpy.matlab_export PREFIX_transformation_tracking_leds_to_camera_system.yml
%
%   The MTT has to have the videos, the calibration and the time base set (in multitrack: add the cameras, load
%   the calibration, assign the time base, save). Frame index fridx of multitrackpy is time point fridx + 1 of the
%   MTT, so the time base has to be the one of the videos that were tracked.
%
%   opts (all optional):
%     out           file to save the result to ('' = do not save). Required if an MTT file name is given.
%     import_model  replace the object model (space_coord, ledname) by the one of the pose file (default true).
%                   Head frame, rotation center and anatomical points of the MTT are kept as they are; they refer
%                   to the coordinate system of the object model and have to be checked if that has changed.
%     import_xyplane  replace the xy plane by the one of the pose file, if it has one (default true). As for planes
%                   marked in multitrack, z points down: up is [0 0 -1]'.
%     import_anatomy  add the anatomical points of the pose file, if it has some (default true): le, re (eyes) and
%                   ln, rn (nostrils; multitrackpy has one nose, its position is used for both). Points of the MTT
%                   with the same names are replaced, others are kept.
%     clear         remove all existing poses first (default true). Poses for another object model are not valid
%                   for the new one.
%     chunk         number of frames reprojected at once (default 20000)
%     verbose       print what is done (default true)
%
%   Imported frames get the detection type of the pose file: 5 for the new method of multitrackpy (not known to
%   multitrack, which therefore never overwrites these frames), or 0/1/2 for its legacy method.
%
%   Requires bboanalysis_m (multitrack, bbo_tools, bbo_tools_legacy) on the MATLAB path.

defaultopts = struct('out', '', 'import_model', true, 'import_xyplane', true, 'import_anatomy', true, ...
    'clear', true, 'chunk', 20000, 'verbose', true);
if nargin < 3 || isempty(opts)
    opts = struct;
end
optnames = fieldnames(defaultopts);
for k = 1:numel(optnames)
    if ~isfield(opts, optnames{k})
        opts.(optnames{k}) = defaultopts.(optnames{k});
    end
end

%% Load
ui = [];
v = [];
if ischar(mt) || isstring(mt)
    assert(~isempty(opts.out), 'import_multitrackpy:noOutput', ...
        'Give the file to save to as opts.out when importing into an MTT file.');
    [mt, ui, v] = mtt_load(char(mt));
end
imp = load(char(posefile), '-mat');
assert(isfield(imp, 'frames') && isfield(imp, 'T') && isfield(imp, 'ea') && isfield(imp, 'space_coord'), ...
    'import_multitrackpy:invalidFile', '%s is not a pose file of multitrackpy.matlab_export.', char(posefile));

frames = double(imp.frames(:)');
nimp = numel(frames);
nT = numel(mt.t);
nvid = numel(mt.vidname);
assert(nT > 0, 'import_multitrackpy:noTimebase', 'The MTT has no time base yet.');
assert(size(imp.T, 1) == nimp && size(imp.ea, 1) == nimp && size(imp.T, 2) == 3 && size(imp.ea, 2) == 3, ...
    'import_multitrackpy:invalidFile', 'T and ea have to be N x 3.');
assert(all(frames >= 1 & frames <= nT & frames == round(frames)), 'import_multitrackpy:frameRange', ...
    'The pose file has frames up to %d, but the MTT has only %d time points.', max(frames), nT);
if isfield(imp, 'n_frames') && imp.n_frames > 0 && imp.n_frames ~= nT
    warning('import_multitrackpy:timebase', ...
        ['The tracked videos have %d frames, but the MTT has %d time points. Poses are assigned by index ', ...
         '(fridx + 1), check that the time base of the MTT is the one of the tracked videos.'], imp.n_frames, nT);
end

%% Object model
nled_old = mt.objmodel.nobjpts;
if opts.import_model
    space_coord = double(imp.space_coord);
    assert(size(space_coord, 1) == 3, 'import_multitrackpy:invalidFile', 'space_coord has to be 3 x nLED.');
    nled = size(space_coord, 2);
    had_model = nled_old > 0 && ~all(isnan(mt.objmodel.space_coord(:)));
    same_model = isequal(size(mt.objmodel.space_coord), size(space_coord)) && ...
        max(abs(mt.objmodel.space_coord(:) - space_coord(:))) <= 1e-9;
    if had_model && ~same_model
        warning('import_multitrackpy:modelChanged', ...
            ['The object model is replaced. Head frame (forwardvec, rightvec, upvec), rotcent, anatomical ', ...
             'points and eye camera poses of the MTT are kept, check them if the coordinate system of the ', ...
             'model has changed.']);
    end
    mt.objmodel.space_coord = space_coord;
    mt.objmodel.nobjpts = nled;
    if isfield(imp, 'ledname')
        mt.objmodel.ledname = reshape(cellstr(imp.ledname), 1, []);
    else
        mt.objmodel.ledname = arrayfun(@(k) sprintf('led%d', k), 1:nled, 'UniformOutput', false);
    end
    mt.objmodel.file = char(posefile);
else
    nled = nled_old;
    assert(nled > 0, 'import_multitrackpy:noModel', 'The MTT has no object model.');
end
model = mt.objmodel.space_coord;

%% Anatomical points (as multitrack.data.getLabeledPoints reads them; same coordinate system as space_coord)
new_anat = opts.import_anatomy && isfield(imp, 'anatpoints') && ~isempty(imp.anatpoints);
if new_anat
    anatpoints = double(imp.anatpoints);
    anatnames = reshape(cellstr(imp.anatpointnames), 1, []);
    assert(size(anatpoints, 1) == 3 && size(anatpoints, 2) == numel(anatnames), ...
        'import_multitrackpy:invalidFile', 'anatpoints has to be 3 x number of anatpointnames.');
    for k = 1:numel(anatnames)
        ind = find(strcmp(anatnames{k}, mt.objmodel.anatpointnames), 1);
        if isempty(ind)
            ind = mt.objmodel.nanatpts + 1;
            mt.objmodel.nanatpts = ind;
            mt.objmodel.anatpointnames{1, ind} = anatnames{k};
        end
        mt.objmodel.anatpoints(1:3, ind) = anatpoints(:, k);
    end
    if isfield(mt.objmodel, 'LeRc_space_coord') && isfield(mt.objmodel, 'ReRc_space_coord') && ...
            ~any(isnan([mt.objmodel.LeRc_space_coord(:); mt.objmodel.ReRc_space_coord(:)]))
        warning('import_multitrackpy:eyeCenters', ...
            ['The MTT has eye positions set by hand (LeRc_space_coord, ReRc_space_coord). They are kept, and ', ...
             'multitrack.data.getEyeCoordinates prefers them to the imported ones.']);
    end
end
nanat = mt.objmodel.nanatpts;
anat_ok = all(~isnan(mt.objmodel.anatpoints), 1);

%% XY plane (camera 1 -> plane, z down)
new_xyplane = opts.import_xyplane && isfield(imp, 'xyplane_R') && isfield(imp, 'xyplane_T');
if new_xyplane
    R = double(imp.xyplane_R);
    assert(isequal(size(R), [3 3]) && numel(imp.xyplane_T) == 3 && max(max(abs(R * R' - eye(3)))) < 1e-6, ...
        'import_multitrackpy:invalidFile', 'xyplane_R has to be a rotation matrix, xyplane_T a vector.');
    if mt.xyplane.solved
        warning('import_multitrackpy:xyplane', 'The xy plane of the MTT is replaced.');
    end
    mt = multitrack.data.setXYPlane(mt, R, double(imp.xyplane_T(:)), char(posefile));
    if isfield(imp, 'xyplane_p') && ~isempty(imp.xyplane_p)
        mt.xyplane.p = double(imp.xyplane_p);
    end
end

%% Data fields
if ~isfield(mt.objdata, 'detection_type') || numel(mt.objdata.detection_type) ~= nT
    mt.objdata.detection_type = nan(nT, 1);
end
if ~isfield(mt.objdata, 'T_raw') || size(mt.objdata.T_raw, 2) ~= nT
    mt.objdata.T_raw = nan(3, nT);
    mt.objdata.ea_raw = nan(3, nT);
end
resized = false;
if ~isequal(size(mt.objdata.reproj), [2 nT nled nvid]) && ~(nvid == 1 && isequal(size(mt.objdata.reproj), [2 nT nled]))
    mt.objdata.reproj = nan(2, nT, nled, nvid);
    resized = true;
end
if ~isfield(mt.objdata, 'ledmark') || size(mt.objdata.ledmark, 3) ~= nled
    if isfield(mt.objdata, 'ledmark') && any(~isnan(mt.objdata.ledmark(:)))
        warning('import_multitrackpy:ledmarks', 'The number of LEDs has changed, manual LED marks are removed.');
    end
    mt.objdata.ledmark = nan(3, nT, nled, nvid);
end
if ~isfield(mt.objdata, 'error') || size(mt.objdata.error, 1) ~= nled || size(mt.objdata.error, 2) ~= nT
    mt.objdata.error = nan(nled, nT, nvid);
end
if ~isfield(mt.objdata, 'error3d') || size(mt.objdata.error3d, 1) ~= nled || size(mt.objdata.error3d, 2) ~= nT
    mt.objdata.error3d = nan(nled, nT);
end
mt.objdata = resize_anat(mt.objdata, 'reproj_anat', [2 nT nanat nvid]);
mt.objdata = resize_anat(mt.objdata, 'anatmark', [3 nT nanat nvid]);

nsolved_before = sum(mt.objdata.solved(:));
if opts.clear || resized
    mt.objdata.T(:) = nan;
    mt.objdata.ea(:) = nan;
    mt.objdata.T_raw(:) = nan;
    mt.objdata.ea_raw(:) = nan;
    mt.objdata.T_adj(:) = nan;
    mt.objdata.ea_adj(:) = nan;
    mt.objdata.solved(:) = false;
    mt.objdata.detection_type(:) = nan;
    mt.objdata.reproj(:) = nan;
    mt.objdata.reproj_anat(:) = nan;
    mt.objdata.error(:) = nan;
    mt.objdata.error3d(:) = nan;
end

%% Poses
T = double(imp.T).';   % 3 x N
ea = double(imp.ea).'; % 3 x N
mt.objdata.T(:, frames) = T;
mt.objdata.ea(:, frames) = ea;
mt.objdata.T_raw(:, frames) = T;
mt.objdata.ea_raw(:, frames) = ea;
mt.objdata.solved(frames) = true;
if isfield(imp, 'detection_type')
    mt.objdata.detection_type(frames) = double(imp.detection_type(:));
else
    mt.objdata.detection_type(frames) = 5;
end
mt.objdata.error(:, frames, :) = nan;
mt.objdata.error3d(:, frames) = nan;

%% Reprojections (as reproj_obj, for many frames at once)
mt.objdata.reproj(:, frames, :, :) = nan;
mt.objdata.reproj_anat(:, frames, :, :) = nan;
points = [model mt.objmodel.anatpoints(:, anat_ok)]; % LEDs, then the anatomical points that have a position
npoints = size(points, 2);
cam_list = find(mt.calind > 0);
if isempty(mt.mc) || isempty(cam_list)
    warning('import_multitrackpy:noCalibration', ...
        'The MTT has no calibration assigned, reprojections are not computed. Use reproj_obj after loading one.');
else
    mcs = cameralib.MultiCamSetupModel.fromMCL(mt.mc);
    offsets = nan(2, mcs.getNumCams());
    for u = cam_list
        offsets(:, mt.calind(u)) = mt.headerdata{u}.offset';
    end
    for c0 = 1:opts.chunk:nimp
        idx = c0:min(c0 + opts.chunk - 1, nimp);
        n = numel(idx);
        mxyz = zeros(3, npoints * n);
        for k = 1:n
            R = pitchrollyaw2rotmat_dg(ea(1, idx(k)), ea(2, idx(k)), ea(3, idx(k)));
            mxyz(:, (k - 1) * npoints + (1:npoints)) = R * points + T(:, idx(k)) * ones(1, npoints);
        end
        ab = mcs.reproject(mxyz, offsets);
        for u = cam_list
            abu = permute(reshape(ab(1:2, :, 1, mt.calind(u)), 2, npoints, n), [1 3 2]); % 2 x n x npoints
            mt.objdata.reproj(:, frames(idx), :, u) = abu(:, :, 1:nled);
            if any(anat_ok)
                mt.objdata.reproj_anat(:, frames(idx), anat_ok, u) = abu(:, :, nled+1:end);
            end
        end
        if opts.verbose
            fprintf('Reprojected %d/%d frames\n', idx(end), nimp);
        end
    end
end

%% Adjusted poses (xy plane, head frame, continuous angles), as after any detection
if new_xyplane && ~opts.clear
    mt = RT_adj_calc(mt); % the new plane also applies to the poses that were kept
else
    mt = RT_adj_calc(mt, frames);
end
if isfield(mt.objmodel, 'eyecamR') && ~isempty(mt.objmodel.eyecamR)
    try
        mt = eyehead_compare(mt, frames);
    catch err
        warning('import_multitrackpy:eyehead', 'eyehead_compare failed: %s', err.message);
    end
end

if opts.verbose
    fprintf('Imported %d poses and an object model with %d LEDs (%d poses before, %d now).\n', ...
        nimp, nled, nsolved_before, sum(mt.objdata.solved(:)));
    if new_xyplane
        fprintf('Imported the xy plane.\n');
    else
        fprintf('No xy plane imported.\n');
    end
    if new_anat
        fprintf('Imported anatomical points: %s\n', strjoin(anatnames, ', '));
    else
        fprintf('No anatomical points imported.\n');
    end
end

%% Save
if ~isempty(opts.out)
    if isempty(ui)
        ui = struct('activeled', 1, 'gsvthresh', 250, 'markrad', 1, 'version', 0.1);
    end
    if isempty(v)
        v = multitrack.version();
    end
    save(char(opts.out), 'mt', 'ui', 'v', '-mat', '-v7.3');
    if opts.verbose
        fprintf('Saved %s\n', char(opts.out));
    end
end
end


function objdata = resize_anat(objdata, name, siz)
% Brings a field with one entry per anatomical point (3rd dimension) to size siz; what was there is kept, new is nan
if isfield(objdata, name) && size(objdata.(name), 2) == siz(2) && size(objdata.(name), 3) == siz(3) && ...
        size(objdata.(name), 4) == siz(4)
    return
end
new = nan(siz);
if isfield(objdata, name)
    old = objdata.(name);
    if size(old, 1) == siz(1) && size(old, 2) == siz(2) && size(old, 3) <= siz(3) && size(old, 4) == siz(4)
        new(:, :, 1:size(old, 3), :) = old;
    end
end
objdata.(name) = new;
end
