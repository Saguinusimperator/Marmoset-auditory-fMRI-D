function FD_sum_max = calculate_cbv_fd(data_path, mean_radius, resize_mag)
% Maximum Euclidean FD in micrometres from SPM rp_*.txt parameters.
% SPM saves rotations in radians; mean_radius is in physical mm (study: 15).
% Divide translations by the image-coordinate scale (CBV study: 10).
% FD(t) = 1000*norm([diff(translation)/resize_mag, mean_radius*diff(rotation)],2).
% The first frame has FD=0 because it has no preceding frame.

%% 加载6rp数据
rp_6 = load(fullfile(data_path, 'rp_pmt2dseq.txt'));

%% 计算FD
[~, ~, FD_sum_max] = rp_FD(rp_6, mean_radius, resize_mag);
FD_sum_max = FD_sum_max*1000; % mm to um

end

function [FD_6rp, FD_sum, FD_sum_max] = rp_FD(rp_6, mean_radius, resize_mag)

% spm_realign saves spm_imatrix rotations directly, in radians.
% Its diagnostic plot alone converts rotations to degrees for display.
rp_mm = rp_6;
rp_mm(:,4:6) = rp_mm(:,4:6)*mean_radius;
% Convert translations from enlarged image coordinates to physical mm.
rp_mm(:,1:3) = rp_mm(:,1:3)./resize_mag;

% Framewise Displacement
% 6rp
FD_6rp = [zeros(1,6); diff(rp_mm)];
% sum
FD_sum = sqrt(sum(FD_6rp.^2, 2));
% max
FD_sum_max = max(FD_sum);
end
