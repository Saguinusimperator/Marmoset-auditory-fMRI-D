function result = process_cbv_motion_pca(motion_file, pca_image_file, muscle_mask_file, output_dir, discard_pca_frames)
%PROCESS_MOTION_PCA Calculate the study's 22 nuisance regressors for one run.
% Inputs are explicit paths: six-column motion TXT, 4D PCA-source NIfTI,
% and muscle-mask NIfTI on the same voxel grid. Requires SPM12, Image
% Processing Toolbox, and Statistics and Machine Learning Toolbox.
% discard_pca_frames defaults to 4: PCA uses the full acquisition, then drops
% its leading frames to match the motion parameters and preprocessed EPI.
if nargin < 5, discard_pca_frames = 4; end

%% Read the motion parameters, PCA source image, and muscle mask
motion = load(motion_file);
fMRI_data = spm_read_vols(spm_vol(pca_image_file));
mask = spm_read_vols(spm_vol(muscle_mask_file));
assert(size(motion,2) == 6 && size(motion,1) == size(fMRI_data,4)-discard_pca_frames, ...
    'Provide six motion columns with one row per retained EPI frame.');
assert(isequal(size(squeeze(fMRI_data(:,:,:,1))), size(mask)), ...
    'The muscle mask and PCA source image must share a voxel grid.');

%% Retain the original reshaped-mask erosion and voxel ordering
mask_reshaped = reshape(mask, [size(mask,1), size(mask,2)*size(mask,3)]);
mask_reshaped = imerode(mask_reshaped, strel('square',3));
eroded_mask = reshape(mask_reshaped, size(mask));
voxel_indices = find(eroded_mask > 0);
image_reshaped = reshape(fMRI_data, [], size(fMRI_data,4));
masked_data = image_reshaped(voxel_indices,:);

%% Standardize each voxel time series and retain the first ten PCA scores
noise = (masked_data-mean(masked_data,2))./std(masked_data,0,2);
[~, score, latent] = pca(noise', 'algorithm', 'svd');
assert(sum(sort(latent,'descend')-latent) == 0, 'Unexpected PCA component ordering.');
pc_count = 10;
pca_scores = score(discard_pca_frames+1:end,1:pc_count);

%% Motion, first differences, and PCA in the original column order
% The first difference's initial row equals the initial motion row.
motion_difference = motion-[zeros(1,6); motion(1:end-1,:)];
nuisance = [motion motion_difference pca_scores];
for k = 1:size(nuisance,2)
    column = nuisance(:,k);
    nuisance(:,k) = (column-mean(column))/std(column);
end

%% Return and save the regressors without changing the source files
column_names = [arrayfun(@(k) sprintf('motion_%d',k), 1:6, 'UniformOutput',false), ...
    arrayfun(@(k) sprintf('motion_difference_%d',k), 1:6, 'UniformOutput',false), ...
    arrayfun(@(k) sprintf('muscle_pc_%d',k), 1:10, 'UniformOutput',false)];
result = struct('nuisance',nuisance, 'discard_pca_frames',discard_pca_frames, ...
    'pc_count',pc_count, 'eroded_mask_voxel_count',numel(voxel_indices));
result.column_names = column_names;
if ~isfolder(output_dir), mkdir(output_dir); end
save(fullfile(output_dir, 'motion_pca_regressors.txt'), 'nuisance', '-ascii');
save(fullfile(output_dir, 'motion_pca_regressors.mat'), '-struct', 'result');
end
