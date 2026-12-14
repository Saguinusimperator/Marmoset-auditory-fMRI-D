function all_cm = bold_group_distatis(prepared_dir, atlas_file, animal_ids, output_file)
% Animal condition maps -> CoSMoMVPA RDMs -> weighted DISTATIS compromise.
% Add SPM12 and CoSMoMVPA to the MATLAB path before calling.
% prepared_dir contains <animal>_conditions.nii.gz and <animal>_valid.nii.gz.
% atlas_file contains MBM subarea labels 34:57 on the same grid.
% Outputs all_cm (8 x 8 x 24), animal RDMs, ROI IDs and condition labels.
roi_ids = 34:57;
conditions = {'P-I','T-I','W-I','K-I','P-S','T-S','W-S','K-S'};
scratch = tempname;
mkdir(scratch);
cleanup = onCleanup(@() rmdir(scratch,'s')); %#ok<NASGU>
atlas_ds = read_dataset(atlas_file,scratch);
animal_data = cell(numel(animal_ids),1);
animal_valid = cell(numel(animal_ids),1);
for a = 1:numel(animal_ids)
    animal_data{a} = read_dataset(fullfile(prepared_dir,[animal_ids{a} '_conditions.nii.gz']),scratch);
    animal_valid{a} = read_dataset(fullfile(prepared_dir,[animal_ids{a} '_valid.nii.gz']),scratch);
end
all_cm = zeros(8,8,numel(roi_ids));
animal_rdms = zeros(8,8,numel(roi_ids),numel(animal_ids));
for r = 1:numel(roi_ids)
    datasets = cell(numel(animal_ids),1);
    for a = 1:numel(animal_ids)
        ds = animal_data{a};
        valid = animal_valid{a};
        assert(isequal(ds.fa,atlas_ds.fa) && isequal(ds.a.vol,atlas_ds.a.vol), 'Atlas and condition image grids must match.');
        selected = atlas_ds.samples==roi_ids(r) & valid.samples>0;
        ds = cosmo_slice(ds,selected,2);
        ds.sa.targets = (1:8)';
        ds.sa.chunks = ones(8,1);
        measure = cosmo_dissimilarity_matrix_measure(ds);
        measure.sa.chunks = a*ones(size(measure.samples,1),1);
        datasets{a} = measure;
        lower = tril(cosmo_unflatten(measure,1),-1);
        animal_rdms(:,:,r,a) = lower+lower';
    end
    compromise = cosmo_distatis(cosmo_stack(datasets));
    all_cm(:,:,r) = cosmo_unflatten(compromise,1);
end
folder = fileparts(output_file);
if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
save(output_file,'all_cm','animal_rdms','roi_ids','animal_ids','conditions');
end

function ds = read_dataset(path,scratch)
% CoSMoMVPA's bundled NIfTI reader expects an uncompressed .nii file.
if endsWith(path,'.gz')
    files = gunzip(path,scratch);
    path = files{1};
end
ds = cosmo_fmri_dataset(path);
end
