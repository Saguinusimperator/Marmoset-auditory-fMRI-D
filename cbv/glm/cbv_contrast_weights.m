function [cont_name, my_weights] = cbv_contrast_weights
%% Abstract
% Set the contrast weight for all combinations of conditions
% Task design: 16 conditions
% 1. 1-4: 4 intact calls
% 2. 5-8: 4 phase-scrambled calls
% 3. 9-12: 4 time-shifted calls
% 4. 13-16: 4 random frequency short beeps

% Contrast:
%% 1.Simple contrast: 1-12
call_type = num2cell(1:12);
call_type = cellfun(@(x) num2str(x, '%02d'), call_type, 'Uniformoutput', false);
cond_name_all = call_type;
cont_name = cond_name_all;

cond_num = 1:12;
my_weights = zeros(max(cond_num));
my_weights(logical(eye(size(my_weights)))) = 1;
my_weights = num2cell(my_weights, 2);

%% 2.Category combinations:
% 13-all sound
cont_name{13} = 'all_sound';
my_weights{13} = [ones(1,16)];
% 14-intact calls
cont_name{14} = 'ori_all';
my_weights{14} = [ones(1,4)];
% 15-phase-scrambled calls
cont_name{15} = 'scr1_all';
my_weights{15} = [zeros(1,4) ones(1,4)];
% 16-time-shifted calls
cont_name{16} = 'scr2_all';
my_weights{16} = [zeros(1,8) ones(1,4)];
% 17-beeps
cont_name{17} = 'tone_all';
my_weights{17} = [zeros(1,12) ones(1,4)];

%% 3.Simple Differences
% 18-phee ori-scr1
cont_name{18} = 'phee_diff_ori_scr1';
my_weights{18} = [1 0 0 0 -1];
% 19-trill ori-scr1
cont_name{19} = 'trill_diff_ori_scr1';
my_weights{19} = [0 1 0 0 0 -1];
% 20-twitter ori-scr1
cont_name{20} = 'twitter_diff_ori_scr1';
my_weights{20} = [0 0 1 0 0 0 -1];
% 21-tsikek ori-scr1
cont_name{21} = 'tsikek_diff_ori_scr1';
my_weights{21} = [0 0 0 1 0 0 0 -1];

% 22-phee ori-scr2
cont_name{22} = 'phee_diff_ori_scr2';
my_weights{22} = [1 0 0 0 zeros(1,4) -1];
% 23-trill ori-scr2
cont_name{23} = 'trill_diff_ori_scr2';
my_weights{23} = [0 1 0 0 zeros(1,4) 0 -1];
% 24-twitter ori-scr2
cont_name{24} = 'twitter_diff_ori_scr2';
my_weights{24} = [0 0 1 0 zeros(1,4) 0 0 -1];
% 25-tsikek ori-scr2
cont_name{25} = 'tsikek_diff_ori_scr2';
my_weights{25} = [0 0 0 1 zeros(1,4) 0 0 0 -1];

% 26-phee scr1-scr2
cont_name{26} = 'phee_diff_ori_scr2';
my_weights{26} = [zeros(1,4) 1 0 0 0 -1];
% 27-trill scr1-scr2
cont_name{27} = 'trill_diff_ori_scr2';
my_weights{27} = [zeros(1,4) 0 1 0 0 0 -1];
% 28-twitter scr1-scr2
cont_name{28} = 'twitter_diff_ori_scr2';
my_weights{28} = [zeros(1,4) 0 0 1 0 0 0 -1];
% 29-tsikek scr1-scr2
cont_name{29} = 'tsikek_diff_ori_scr2';
my_weights{29} = [zeros(1,4) 0 0 0 1 0 0 0 -1];

%% 2.Category Differences:
% 30- intact calls - phase-scrambled calls
cont_name{30} = 'all_diff_ori_scr1';
my_weights{30} = [ones(1,4) -1*ones(1,4)];
% 31- intact calls - time-shifted calls
cont_name{31} = 'all_diff_ori_scr2';
my_weights{31} = [ones(1,4) zeros(1,4) -1*ones(1,4)];
% 32- phase-scrambled calls - time-shifted calls
cont_name{32} = 'all_diff_scr1_scr2';
my_weights{32} = [zeros(1,4) ones(1,4) -1*ones(1,4)];
% 33- intact calls - beeps
cont_name{33} = 'all_diff_ori_tone';
my_weights{33} = [ones(1,4) zeros(1,8) -1*ones(1,4)];
% 34- phase-scrambled calls - beeps
cont_name{34} = 'all_diff_scr1_tone';
my_weights{34} = [zeros(1,4) ones(1,4) zeros(1,4) -1*ones(1,4)];
% 35- time-shifted calls - beeps
cont_name{35} = 'all_diff_scr2_tone';
my_weights{35} = [zeros(1,8) ones(1,4) -1*ones(1,4)];
end
