function result = evaluate_bold_activation(tmap_file, atlas_file, level)
% One-sided uncorrected p thresholds; retain clusters of at least 50 voxels.
tmap = spm_read_vols(spm_vol(tmap_file));
atlas = spm_read_vols(spm_vol(atlas_file));
if strcmp(level,'run')
    p_threshold = 0.05;
    minimum_bilateral_count = 4;
elseif strcmp(level,'session')
    p_threshold = 0.01;
    minimum_bilateral_count = 10;
else
    error('Choose run or session.');
end
model = load(fullfile(fileparts(tmap_file),'SPM.mat'),'SPM');
erdf = model.SPM.xX.erdf;
t_threshold = spm_u(p_threshold,[1 erdf],'T');
binary_map = tmap > t_threshold;
components = bwconncomp(binary_map,18);
areas = cellfun(@numel,components.PixelIdxList);
kept = components.PixelIdxList(areas>=50);
kept = vertcat(kept{:});
selected_map = false(size(binary_map));
selected_map(kept) = true;
selected_map = selected_map & atlas==7;
selected_map = selected_map(:,16:22,:);
left = selected_map(1:74,:,:);
right = selected_map(75:end,:,:);
left_counts = squeeze(sum(sum(left,1),3));
right_counts = squeeze(sum(sum(right,1),3));
result.bilateral_slices = left_counts>minimum_bilateral_count & right_counts>minimum_bilateral_count;
result.qualified = any(result.bilateral_slices);
result.left_counts = left_counts;
result.right_counts = right_counts;
result.p_threshold = p_threshold;
result.erdf = erdf;
result.t_threshold = t_threshold;
end
