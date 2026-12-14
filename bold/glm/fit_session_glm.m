function spm_file = fit_session_glm(session_dir, all_run_ids, accepted_run_ids, onset_file, estimate_model)
% Original A6: jointly model the accepted runs, retaining separate run blocks.
if nargin < 5, estimate_model = true; end
runs = make_bold_runs(session_dir,all_run_ids,accepted_run_ids,onset_file);
spm_file = fit_bold_glm(runs,fullfile(session_dir,'Functions','AllScans'),estimate_model);
end
