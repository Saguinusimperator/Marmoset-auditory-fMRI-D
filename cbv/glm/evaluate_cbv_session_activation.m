function result = evaluate_cbv_session_activation(session_dir, accepted_run_ids, atlas_file)
% Original A7: screen the non-eye session model before the eye model.
result = evaluate_cbv_activation(fullfile(session_dir,'Functions','Allscans','spmT_0013.nii'),atlas_file,'session');
result.run_ids = accepted_run_ids;
save(fullfile(session_dir,'session_qc.mat'),'-struct','result');
end
