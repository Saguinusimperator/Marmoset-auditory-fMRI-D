function model_dirs = fit_cbv_run_glm(session_dir, all_run_ids, onset_file, mask_file, estimate_model, selected_run_ids)
% Original A3: one independent GLM per run, before activation/motion selection.
if nargin < 5, estimate_model = true; end
if nargin < 6, selected_run_ids = all_run_ids; end
runs = make_cbv_runs(session_dir,all_run_ids,selected_run_ids,onset_file);
model_dirs = cell(1,numel(runs));
for k = 1:numel(runs)
    model_dirs{k} = fullfile(session_dir,'Functions',sprintf('%02d',runs(k).run_id));
    spm_file = fit_cbv_glm(runs(k),model_dirs{k},mask_file,false);
    if estimate_model, estimate_cbv_glm(spm_file,'none'); end
end
end
