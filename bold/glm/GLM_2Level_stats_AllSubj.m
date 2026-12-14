function GLM_2Level_stats_AllSubj(path_work, Animal_path_all, spm_file, levels)

if ~isfolder(path_work), mkdir(path_work); end
assert(~isfile(fullfile(path_work,'SPM.mat')), 'Choose a fresh second-level output directory.');

my_batch = get_batch_model_ff(path_work, Animal_path_all, spm_file, levels);
spm_jobman('run',my_batch);

my_batch = get_batch_estimate(fullfile(path_work, 'SPM.mat'));
spm_jobman('run',my_batch);

my_batch = get_batch_contrast(fullfile(path_work, 'SPM.mat'), spm_file);
spm_jobman('run',my_batch);
end

function matlabbatch = get_batch_model_ff(path_work, Animal_path_all, spm_file, levels)
matlabbatch{1}.spm.stats.factorial_design.dir = {path_work};
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(1).name = 'subject';
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(1).dept = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(1).variance = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(1).gmsca = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(1).ancova = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(2).name = 'kind';
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(2).dept = 1;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(2).variance = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(2).gmsca = 0;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fac(2).ancova = 0;
%%
contrast_file_all = cellfun(@(x) fullfile(x, spm_file), Animal_path_all, 'UniformOutput',false);
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fsuball.specall.scans = contrast_file_all;
%%
matlabbatch{1}.spm.stats.factorial_design.des.fblock.fsuball.specall.imatrix = levels;
%%
matlabbatch{1}.spm.stats.factorial_design.des.fblock.maininters{1}.fmain.fnum = 1;
matlabbatch{1}.spm.stats.factorial_design.des.fblock.maininters{2}.fmain.fnum = 2;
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
matlabbatch{1}.spm.stats.con.consess{1}.tcon.weights = [1 0.25 0.25 0.25 0.25];
matlabbatch{1}.spm.stats.con.consess{1}.tcon.sessrep = 'replsc';
matlabbatch{1}.spm.stats.con.delete = 0;
end
