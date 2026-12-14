function fit_second_level_glm(contrast_directories, output_dir, mode, contrast_ids, subject_indices)
% Original C1: explicit session contrast directories replace inventory tables.
% Single: sessions from one animal. All: subject_indices identifies four animals.
spm('defaults','FMRI');
spm_get_defaults('mat.format','-v7');
spm_jobman('initcfg');
if strcmp(mode,'Single')
    assert(numel(contrast_directories)>=2,'Supply at least two qualified sessions for the within-animal second-level model.');
elseif strcmp(mode,'All')
    assert(numel(subject_indices)==numel(contrast_directories) && ...
        isequal(unique(subject_indices(:))',(1:4)), 'Map each selected session to one of the four animals (indices 1:4).');
else
    error('Choose Single or All.');
end
for k = contrast_ids
    filename = sprintf('con_%04d.nii',k);
    files = cellfun(@(folder) fullfile(folder,filename),contrast_directories,'UniformOutput',false);
    assert(all(cellfun(@isfile,files)),'Supply every selected contrast image.');
    destination = fullfile(output_dir,sprintf('contrast_%04d',k));
    if strcmp(mode,'Single')
        GLM_2Level_stats_SingleSubj(destination,contrast_directories,filename);
    else
        levels = [ones(numel(subject_indices),1),subject_indices(:),ones(numel(subject_indices),1)];
        GLM_2Level_stats_AllSubj(destination,contrast_directories,filename,levels);
    end
end
end
