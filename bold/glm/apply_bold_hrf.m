function apply_bold_hrf(spm_file)
% Rebuild stimulus columns with the explicit BOLD HRF before estimation.
% Preserve SPM's onset construction, convolution, microtime sampling and
% within-condition orthogonalisation, leaving nuisance/run constants intact.
loaded = load(spm_file,'SPM');
SPM = loaded.SPM;
[basis, parameters] = bold_hrf(SPM.xBF.dt,SPM.xBF.T);
SPM.xBF.bf = spm_orth(basis);
SPM.xBF.hrf_parameters = parameters;
for s = 1:numel(SPM.Sess)
    U = spm_get_ons(SPM,s);
    [X,~,Fc] = spm_Volterra(U,SPM.xBF.bf,SPM.xBF.Volterra);
    X = X((0:SPM.nscan(s)-1)*SPM.xBF.T+SPM.xBF.T0+32,:);
    for i = 1:numel(Fc)
        if i <= numel(U) && (~isfield(U(i),'orth') || U(i).orth)
            p = ones(size(Fc(i).i));
        else
            p = Fc(i).p;
        end
        for j = 1:max(p)
            X(:,Fc(i).i(p==j)) = spm_orth(X(:,Fc(i).i(p==j)));
        end
    end
    SPM.xX.X(SPM.Sess(s).row,SPM.Sess(s).col(1:size(X,2))) = X;
    SPM.Sess(s).U = U;
    SPM.Sess(s).Fc = Fc;
end
save(spm_file,'SPM','-v7');
end
