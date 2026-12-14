function [accepted_run_ids, qc] = select_qualified_runs(session_dir, run_ids, bilateral_activation)
% Original A5: combine run activation with maximum FD in micrometres.
max_fd = zeros(size(run_ids));
for k = 1:numel(run_ids)
    max_fd(k) = calculateFD(fullfile(session_dir,'Results',sprintf('%02d',run_ids(k))),15,6);
end
qc.run_ids = run_ids;
qc.bilateral_activation = logical(bilateral_activation);
qc.max_fd_um = max_fd;
qc.QR250 = logical(bilateral_activation) & max_fd<250;
qc.QR125 = logical(bilateral_activation) & max_fd<125;
accepted_run_ids = run_ids(qc.QR250);
save(fullfile(session_dir,'run_qc.mat'),'-struct','qc');
end
