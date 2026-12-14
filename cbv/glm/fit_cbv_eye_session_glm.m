function spm_file = fit_cbv_eye_session_glm(session_dir, all_run_ids, accepted_run_ids, onset_file, eye_file, eye_run_ids, mask_file, estimate_model)
% Original B2: add eye covariates to the accepted session's run blocks.
% eye_file may contain preconvolved eye_hrf/eye_difference_hrf or eye_open_index.
if nargin < 8, estimate_model = true; end
runs = make_cbv_runs(session_dir,all_run_ids,accepted_run_ids,onset_file);
eye = load(eye_file);
for k = 1:numel(runs)
    [available, column] = ismember(runs(k).run_id,eye_run_ids);
    if ~available, continue; end
    if isfield(eye,'eye_hrf') && isfield(eye,'eye_difference_hrf')
        trace = eye.eye_hrf(:,column);
        difference = eye.eye_difference_hrf(:,column);
    else
        raw = eye.eye_open_index(:,column);
        trace = conv(raw,cbv_hrf(3));
        difference = conv([0;diff(raw)],cbv_hrf(3));
        trace = trace(1:numel(raw));
        difference = difference(1:numel(raw));
    end
    if nnz(trace) > 1
        base = load(runs(k).nuisance_file);
        regressor_data = [trace difference base];
        runs(k).nuisance_file = fullfile(session_dir,'Results', ...
            sprintf('%02d',runs(k).run_id),'Multi_Regessor_eye.txt');
        save(runs(k).nuisance_file,'regressor_data','-ascii');
        runs(k).eye_included = true;
    end
end
spm_file = fit_cbv_glm(runs,fullfile(session_dir,'Functions','Allscans_eye'),mask_file,estimate_model);
end
