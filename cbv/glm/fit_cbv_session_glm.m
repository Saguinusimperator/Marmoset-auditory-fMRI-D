function spm_file = fit_cbv_session_glm(session_dir, all_run_ids, accepted_run_ids, onset_file, mask_file, estimate_model)
% Original A6: jointly model the accepted runs, retaining separate run blocks.
if nargin < 6, estimate_model = true; end
runs = make_cbv_runs(session_dir,all_run_ids,accepted_run_ids,onset_file);
spm_file = fit_cbv_glm(runs,fullfile(session_dir,'Functions','Allscans'),mask_file,estimate_model);
end
