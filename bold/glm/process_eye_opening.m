function result = process_eye_opening(candidate_files, recording_indices, run_ids, timing, output_dir)
%PROCESS_EYE_OPENING Prepare eye nuisance regressors for one session.
% candidate_files: all candidate area TXT paths used for session normalization.
%                  Each file has one header line; column 2 is largest-component area.
% recording_indices: selected entries in candidate_files, in desired output order.
% run_ids: corresponding numeric fMRI run IDs, in that same order.
% timing: struct with frame_rate (Hz), TR (seconds), run_duration (seconds).
% output_dir: destination for the MAT result and per-run two-column TXT files.
% The original alignment rule retains the tail of each selected recording.
% Uses the explicit study BOLD HRF; SPM12 supplies spm_Gpdf.

assert(numel(recording_indices) == numel(run_ids), 'Pair each selected recording with one fMRI run ID.');
assert(exist('spm_Gpdf', 'file') == 2, 'Add SPM12 to the MATLAB path before processing eye data.');
retained_frames = timing.run_duration * timing.frame_rate;
downsample_factor = timing.frame_rate * timing.TR;
assert(retained_frames == fix(retained_frames) && downsample_factor == fix(downsample_factor), ...
    'Run duration and TR must correspond to whole numbers of eye samples.');

%% Normalize using every candidate recording in the session
areas = cell(1, numel(candidate_files));
area_files = cell(size(candidate_files));
for k = 1:numel(candidate_files)
    pixel_data = readmatrix(candidate_files{k}, 'FileType', 'text', 'NumHeaderLines', 1);
    areas{k} = pixel_data(:,2);
    [~, name, extension] = fileparts(candidate_files{k});
    area_files{k} = [name extension]; % Store filenames rather than local root paths.
end
session_max_area = max(cellfun(@max, areas));

%% Extract the selected run windows and downsample directly
eye_open_index = [];
for k = 1:numel(recording_indices)
    normalized_area = areas{recording_indices(k)} / session_max_area;
    run_area = normalized_area(max(1, end-retained_frames+1):end);
    eye_open_index(:,k) = run_area(1:downsample_factor:end); %#ok<SAGROW>
end

%% First difference and separate study BOLD HRF convolutions
eye_first_difference = [zeros(1, numel(run_ids)); diff(eye_open_index)];
[hrf_kernel, hrf_parameters] = bold_hrf(timing.TR);
eye_hrf = zeros(size(eye_open_index));
eye_difference_hrf = zeros(size(eye_open_index));
for k = 1:numel(run_ids)
    trace_convolved = conv(eye_open_index(:,k), hrf_kernel);
    difference_convolved = conv(eye_first_difference(:,k), hrf_kernel);
    eye_hrf(:,k) = trace_convolved(1:size(eye_open_index,1));
    eye_difference_hrf(:,k) = difference_convolved(1:size(eye_open_index,1));
end

%% Return and save the result and its run correspondence
result = struct('eye_open_index',eye_open_index, ...
    'eye_first_difference',eye_first_difference, 'eye_hrf',eye_hrf, ...
    'eye_difference_hrf',eye_difference_hrf, 'run_ids',run_ids, ...
    'recording_indices',recording_indices, 'timing',timing, ...
    'retained_frames',retained_frames, 'downsample_factor',downsample_factor, ...
    'session_max_area',session_max_area, 'hrf_kernel',hrf_kernel, ...
    'hrf_parameters',hrf_parameters);
result.area_files = area_files;
if ~isfolder(output_dir), mkdir(output_dir); end
save(fullfile(output_dir, 'eye_opening_regressors.mat'), '-struct', 'result');
for k = 1:numel(run_ids)
    nuisance = [eye_hrf(:,k), eye_difference_hrf(:,k)];
    writematrix(nuisance, fullfile(output_dir, ...
        sprintf('eye_nuisance_run_%02d.txt', run_ids(k))), 'Delimiter', 'tab');
end
end
