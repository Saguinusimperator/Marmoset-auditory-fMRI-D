function spm_file = fit_cbv_glm(runs, output_dir, mask_file, estimate_model)
% Fit the original CBV model to one run or a session's selected runs.
% runs contains epi_file, nuisance_file, onsets, run_id, eye_included.
% Set estimate_model=false to inspect the specified model before estimation.
if nargin < 4, estimate_model = true; end
if ~isfolder(output_dir), mkdir(output_dir); end
spm_file = fullfile(output_dir, 'SPM.mat');
assert(~isfile(spm_file), 'SPM.mat already exists; choose a fresh model output directory.');
spm('defaults','FMRI');
spm_get_defaults('mat.format','-v7'); % Preserve Unicode paths in SPM.mat.
spm_jobman('initcfg');
names = arrayfun(@(k) sprintf('%02d',k),1:16,'UniformOutput',false);
for k = 1:numel(runs)
    headers = spm_vol(runs(k).epi_file);
    regressors = load(runs(k).nuisance_file);
    assert(size(regressors,1) == numel(headers), 'Match the nuisance rows to the EPI frames.');
    expected_columns = 22 + 2*runs(k).eye_included;
    assert(size(regressors,2) == expected_columns, 'Use 22 motion/PCA columns, plus two leading eye columns when included.');
    sess(k).scans = arrayfun(@(n) sprintf('%s,%d',runs(k).epi_file,n), ...
        (1:numel(headers))','UniformOutput',false); %#ok<AGROW>
    sess(k).cond = struct('name',names, 'onset',reshape(runs(k).onsets,1,[]), ...
        'duration',17.2, 'tmod',0, 'pmod',struct('name',{},'param',{},'poly',{}), 'orth',1);
    sess(k).multi = {''};
    sess(k).regress = struct('name',{},'val',{});
    sess(k).multi_reg = {runs(k).nuisance_file};
    sess(k).hpf = 128;
end
batch = cbv_model_batch({output_dir},'secs',3,sess,mask_file);
spm_jobman('run',batch);
apply_cbv_hrf(spm_file);
if estimate_model, estimate_cbv_glm(spm_file); end
end
