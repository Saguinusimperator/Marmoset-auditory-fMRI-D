function [hrf, p] = bold_hrf(RT, T)
% Study BOLD HRF, using SPM's two-gamma formulation explicitly.
% p = [response delay, undershoot delay, response dispersion,
%      undershoot dispersion, response/undershoot ratio, onset, length].
% CBV uses the separate cbv_hrf function and its own parameter vector.
if nargin < 2, T = 16; end
p = [2.7 10 1 1 6 0 32];
dt = RT/T;
u = (0:ceil(p(7)/dt))-p(6)/dt;
hrf = spm_Gpdf(u,p(1)/p(3),dt/p(3)) ...
    - spm_Gpdf(u,p(2)/p(4),dt/p(4))/p(5);
hrf = hrf((0:floor(p(7)/RT))*T+1);
hrf = hrf'/sum(hrf);
end
