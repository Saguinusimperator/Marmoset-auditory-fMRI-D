function result = evaluate_session_activation(session_dir, accepted_run_ids, atlas_file)
% Original A7: screen the non-eye session model before the eye model.
result = evaluate_bold_activation(fullfile(session_dir,'Functions','AllScans','spmT_0031.nii'),atlas_file,'session');
result.run_ids = accepted_run_ids;
save(fullfile(session_dir,'session_qc.mat'),'-struct','result');
end
