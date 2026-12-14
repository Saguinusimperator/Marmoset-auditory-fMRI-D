function estimate_bold_glm(spm_file, contrast_replication)
% Estimate a specified model, then apply the original stimulus/eye contrasts.
if nargin < 2, contrast_replication = 'replsc'; end
spm('defaults','FMRI');
spm_get_defaults('mat.format','-v7');
spm_jobman('initcfg');
spm_jobman('run',MY_1st_level_analysis_estimate_batch_struct(spm_file));
[names, weights] = Set_ContrastWeight_all;
spm_jobman('run',MarmosetAuditory_1stLevel_ContrastManager_BatchStruct(spm_file,names,weights,contrast_replication));
loaded = load(spm_file,'SPM');
sessions = loaded.SPM.Sess;
eye_included = arrayfun(@(s) size(s.C.C,2)==24,sessions);
if any(eye_included)
    eye_weights = cell(1,numel(sessions));
    difference_weights = cell(1,numel(sessions));
    for k = 1:numel(sessions)
        width = numel(sessions(k).U) + size(sessions(k).C.C,2);
        eye_weights{k} = zeros(1,width);
        difference_weights{k} = zeros(1,width);
        if eye_included(k)
            eye_weights{k}(17) = 1;
            difference_weights{k}(18) = 1;
        end
    end
    weights = {cell2mat(eye_weights)/sum(eye_included), ...
        cell2mat(difference_weights)/sum(eye_included)};
    spm_jobman('run',MarmosetAuditory_1stLevel_ContrastManager_BatchStruct( ...
        spm_file,{'eye opening','eye opening De'},weights,'none'));
end
end
