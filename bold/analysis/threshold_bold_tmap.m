function result = threshold_bold_tmap(spm_mat, tmap_file, mask_file, output_file, method, alpha)
% Two-sided BOLD group maps; method='fdr' (q=.05) or 'uncorrected' (p=.01).
% FDR family is every finite voxel inside the explicit whole-brain mask.
% Opposite signs are clustered separately; retain >=50 voxels, 26-connectivity.
if nargin<6
    if strcmp(method,'fdr'), alpha=.05; else, alpha=.01; end
end
model = load(spm_mat,'SPM');
df = model.SPM.xX.erdf;
V = spm_vol(tmap_file);
t = spm_read_vols(V);
M = spm_vol(mask_file);
assert(isequal(V.dim,M.dim) && max(abs(V.mat(:)-M.mat(:)))<1e-5, 'Mask and t image grids must match.');
mask = spm_read_vols(M)>0 & isfinite(t);
p = 2*(1-spm_Tcdf(abs(t(mask)),df));
if strcmp(method,'fdr')
    sorted_p = sort(p);
    accepted = sorted_p <= (1:numel(p))'/numel(p)*alpha;
    if any(accepted), cutoff=max(sorted_p(accepted)); else, cutoff=-Inf; end
    selected = false(size(mask));
    selected(mask) = p<=cutoff;
elseif strcmp(method,'uncorrected')
    cutoff=alpha;
    selected = false(size(mask));
    selected(mask) = p<alpha;
else
    error('Choose fdr or uncorrected.');
end
retained = false(size(mask));
for direction = [-1 1]
    components = bwconncomp(selected & direction*t>0,26);
    sizes = cellfun(@numel,components.PixelIdxList);
    for index=find(sizes>=50)
        retained(components.PixelIdxList{index})=true;
    end
end
output = zeros(size(t));
output(retained)=t(retained);
folder=fileparts(output_file);
if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
V.fname=output_file;
V.dt=[16 0];
spm_write_vol(V,output);
result=struct('method',method,'alpha',alpha,'two_sided',true,'erdf',df, ...
              'p_cutoff',cutoff,'minimum_cluster_voxels',50,'connectivity',26, ...
              'tested_voxels',nnz(mask),'retained_voxels',nnz(retained));
save([output_file '.threshold.mat'],'result');
end
