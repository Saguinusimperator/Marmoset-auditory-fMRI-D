function [qualified, qc] = evaluate_cbv_run_activation(session_dir, run_ids, atlas_file)
% Original A4, with explicit session and run inputs.
qualified = false(size(run_ids));
qc.run_ids = run_ids;
qc.p_threshold = zeros(size(run_ids));
qc.erdf = zeros(size(run_ids));
qc.t_threshold = zeros(size(run_ids));
for k = 1:numel(run_ids)
    tmap = fullfile(session_dir,'Functions',sprintf('%02d',run_ids(k)),'spmT_0013.nii');
    result = evaluate_cbv_activation(tmap,atlas_file,'run');
    qualified(k) = result.qualified;
    qc.p_threshold(k) = result.p_threshold;
    qc.erdf(k) = result.erdf;
    qc.t_threshold(k) = result.t_threshold;
end
qc.bilateral_activation = qualified;
save(fullfile(session_dir,'run_activation_qc.mat'),'-struct','qc');
end
