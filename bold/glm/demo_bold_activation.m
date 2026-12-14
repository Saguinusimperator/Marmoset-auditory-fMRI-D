% The complete one-session BOLD demo, following the original dependency order.
% Add SPM12 to the MATLAB path before running. Outputs use the session's
% Results/<run> and Functions/<model> structure. Choose a fresh output session
% to rerun model specification; existing SPM.mat files are preserved.
repo_dir = fileparts(fileparts(mfilename('fullpath')));
session_dir = fullfile(repo_dir,'demo','subF4_221203');
all_run_ids = 10:17;
onset_file = fullfile(session_dir,'onsets.mat');
atlas_file = fullfile(session_dir,'templates','atlas_vL_croped_downsample_voxelsize.nii');

%% Upstream: motion/PCA, then one GLM per run
motion_output_dir = fullfile(session_dir,'motion_pca','processed');
muscle_mask_file = fullfile(session_dir,'Results','Mus_mask.nii');
for k = 1:numel(all_run_ids)
    run_name = sprintf('%02d',all_run_ids(k));
    input_dir = fullfile(session_dir,'Results',run_name);
    run_output_dir = fullfile(motion_output_dir,['run_' run_name]);
    motion_result = process_motion_pca(fullfile(input_dir,'rp_mt2dseq.txt'), ...
        fullfile(input_dir,'t2dseq.nii'),muscle_mask_file,run_output_dir,1);
    nuisance = motion_result.nuisance;
    save(fullfile(input_dir,'Multi_Regessor.txt'),'nuisance','-ascii');
end
fit_run_glm(session_dir,all_run_ids,onset_file);

%% Run selection: bilateral activation and maximum FD
bilateral = evaluate_run_activation(session_dir,all_run_ids,atlas_file);
[accepted_run_ids,run_qc] = select_qualified_runs(session_dir,all_run_ids,bilateral);
fprintf('Accepted run IDs: %s\n',mat2str(accepted_run_ids));
assert(~isempty(accepted_run_ids),'The session has no accepted runs.');

%% Non-eye session model, then session activation screening
fit_session_glm(session_dir,all_run_ids,accepted_run_ids,onset_file);
session_qc = evaluate_session_activation(session_dir,accepted_run_ids,atlas_file);
assert(session_qc.qualified,'The session did not pass the session activation criterion.');

%% Eye regressors, then the eye-adjusted session model
eye_dir = fullfile(session_dir,'eye');
area_dir = fullfile(eye_dir,'framewise_area');
area_files = {
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031026_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031039_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031051_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031103_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031115_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031127_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031140_0.8.txt'
    'pixels_and_largest_cluster__SubF4_eyeMoive_2212031152_0.8.txt'
};
candidate_files = cellfun(@(name)fullfile(area_dir,name),area_files,'UniformOutput',false);
timing = struct('frame_rate',6,'TR',3,'run_duration',3+16*(18+18));
process_eye_opening(candidate_files,1:8,all_run_ids,timing,fullfile(eye_dir,'processed'));
eye_file = fullfile(session_dir,'eye','processed','eye_opening_regressors.mat');
fit_eye_session_glm(session_dir,all_run_ids,accepted_run_ids,onset_file,eye_file,all_run_ids);
fprintf('The session is ready for explicit selection in fit_second_level_glm.\n');
fprintf('Within-animal second-level estimation requires additional qualified sessions.\n');
