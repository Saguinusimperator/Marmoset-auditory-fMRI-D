function results_mlb = MarmosetAuditory_1stLevel_ContrastManager_BatchStruct(SPM_filepath,name,weights,sessrep)
results_mlb{1}.spm.stats.con.spmmat = {SPM_filepath};

for idx_cont = 1:length(name)
    results_mlb{1}.spm.stats.con.consess{idx_cont}.tcon.name = name{idx_cont};
    results_mlb{1}.spm.stats.con.consess{idx_cont}.tcon.weights = weights{idx_cont};
    results_mlb{1}.spm.stats.con.consess{idx_cont}.tcon.sessrep = sessrep;
end

results_mlb{1}.spm.stats.con.delete = 0;
end
