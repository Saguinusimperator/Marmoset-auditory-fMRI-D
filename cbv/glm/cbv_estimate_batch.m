function estimate_mlb = cbv_estimate_batch(SPM_filepath)

estimate_mlb{1}.spm.stats.fmri_est.spmmat = {SPM_filepath};
estimate_mlb{1}.spm.stats.fmri_est.write_residuals = 0;
estimate_mlb{1}.spm.stats.fmri_est.method.Classical = 1;

end
