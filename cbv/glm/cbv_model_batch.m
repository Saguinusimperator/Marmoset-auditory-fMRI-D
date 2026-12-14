function first_level_analysis_mlb = cbv_model_batch(output_dir,design_unit,EPI_TR,sess,mask_file)
%%
first_level_analysis_mlb{1}.spm.stats.fmri_spec.dir = output_dir;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.timing.units = design_unit;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.timing.RT = EPI_TR;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.timing.fmri_t = 16;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.timing.fmri_t0 = 8;

%%
first_level_analysis_mlb{1}.spm.stats.fmri_spec.sess = sess;

%%
first_level_analysis_mlb{1}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {});
first_level_analysis_mlb{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
first_level_analysis_mlb{1}.spm.stats.fmri_spec.volt = 1;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.global = 'None';
first_level_analysis_mlb{1}.spm.stats.fmri_spec.mthresh = 0.01;
first_level_analysis_mlb{1}.spm.stats.fmri_spec.mask = {mask_file};
first_level_analysis_mlb{1}.spm.stats.fmri_spec.cvi = 'AR(1)';
end
