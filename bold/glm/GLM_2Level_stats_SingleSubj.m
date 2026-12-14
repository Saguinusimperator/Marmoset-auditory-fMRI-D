function GLM_2Level_stats_SingleSubj(path_work, Animal_path_all, spm_file)
if ~exist(path_work, "dir")
    mkdir(path_work);
end
assert(~isfile(fullfile(path_work,'SPM.mat')), 'Choose a fresh second-level output directory.');

my_batch = get_batch_model_ff(path_work, Animal_path_all, spm_file);
spm_jobman('run',my_batch);

my_batch = get_batch_estimate(fullfile(path_work, 'SPM.mat'));
spm_jobman('run',my_batch);

my_batch = get_batch_contrast(fullfile(path_work, 'SPM.mat'), spm_file);
spm_jobman('run',my_batch);
end

function matlabbatch = get_batch_model_ff(path_work, Animal_path_all, spm_file)
matlabbatch{1}.spm.stats.factorial_design.dir = {path_work};
%
contrast_file_all = cellfun(@(x) fullfile(x, spm_file), Animal_path_all, 'UniformOutput',false);
matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = contrast_file_all;
%
matlabbatch{1}.spm.stats.factorial_design.cov = struct('c', {}, 'cname', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.multi_cov = struct('files', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.im = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.em = {''};
matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;
end

function matlabbatch = get_batch_estimate(path_work)
matlabbatch{1}.spm.stats.fmri_est.spmmat(1) = {path_work};
matlabbatch{1}.spm.stats.fmri_est.write_residuals = 0;
matlabbatch{1}.spm.stats.fmri_est.method.Classical = 1;
end

function matlabbatch = get_batch_contrast(path_work, spm_file)
matlabbatch{1}.spm.stats.con.spmmat(1) = {path_work};
matlabbatch{1}.spm.stats.con.consess{1}.tcon.name = spm_file;
matlabbatch{1}.spm.stats.con.consess{1}.tcon.weights = 1;
matlabbatch{1}.spm.stats.con.consess{1}.tcon.sessrep = 'replsc';
matlabbatch{1}.spm.stats.con.delete = 0;
end
