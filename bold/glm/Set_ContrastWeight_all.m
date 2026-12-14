function [cont_name, my_weights] = Set_ContrastWeight_all
% set all contrast
% weights for single condition
call_type = num2cell(1:16);
call_type = cellfun(@(x) num2str(x, '%02d'), call_type, 'Uniformoutput', false);
cond_name_all = call_type;
cont_name = cond_name_all;

cond_num = 1:16;
my_weights = zeros(max(cond_num));
my_weights(logical(eye(size(my_weights)))) = 1;
my_weights = num2cell(my_weights, 2);

% weights for combinations
cont_name = cat(2, cont_name, {'ori', 'scr',...
    'phee_ori', 'trill_ori', 'twitter_ori', 'tsik_ek_ori',...
    'phee_scr', 'trill_scr', 'twitter_scr', 'tsik_ek_scr', ...
    'M02_ori', 'M03_ori', 'M02_scr', 'M03_ori', 'all_sound', ...
    'phee_ori_scr', 'trill_ori_scr', 'twitter_ori_scr', 'tsikek_ori_scr', ...
    'AllCall_ori_scr'});

my_weights{17} = [ones(1,8)]; % con_0017 ori
my_weights{18} = [zeros(1,8) ones(1,8)]; % con_0018 scr

my_weights{19} = [1 0 0 0 1]; % con_0019 phee_ori
my_weights{20} = [0 1 0 0 0 1]; % con_0020 trill_ori
my_weights{21} = [0 0 1 0 0 0 1]; % con_0021 twitter_ori
my_weights{22} = [0 0 0 1 0 0 0 1]; % con_0022 tsik_ek_ori
my_weights{23} = [zeros(1,8) 1 0 0 0 1]; % con_0023 phee_scr
my_weights{24} = [zeros(1,8) 0 1 0 0 0 1]; % con_0024 trill_scr
my_weights{25} = [zeros(1,8) 0 0 1 0 0 0 1]; % con_0025 twitter_scr
my_weights{26} = [zeros(1,8) 0 0 0 1 0 0 0 1]; % con_0026 tsik_ek_scr

my_weights{27} = [ones(1,4)]; % con_0027 02_ori
my_weights{28} = [zeros(1,4) ones(1,4)]; % con_0028 03_ori
my_weights{29} = [zeros(1,8) ones(1,4)]; % con_0029 02_scr
my_weights{30} = [zeros(1,12) ones(1,4)]; % con_0030 03_scr

my_weights{31} = [ones(1,16)]; % con_0031 all sound

my_ori = (reshape(1:8, [4,2]))';
my_scr = (reshape(9:16, [4,2]))';
aa = zeros(1,16);
aa(my_ori(:,1)) = 1;
aa(my_scr(:,1)) = -1;
bb = zeros(1,16);
bb(my_ori(:,2)) = 1;
bb(my_scr(:,2)) = -1;
cc = zeros(1,16);
cc(my_ori(:,3)) = 1;
cc(my_scr(:,3)) = -1;
dd = zeros(1,16);
dd(my_ori(:,4)) = 1;
dd(my_scr(:,4)) = -1;
my_weights{32} = aa; % con_0032 phee ori-scr
my_weights{33} = bb; % con_0033 trill ori-scr
my_weights{34} = cc; % con_0034 twitter ori-scr
my_weights{35} = dd; % con_0035 tsik-ek ori-scr

my_weights{36} = [ones(1,8) -1*ones(1,8)]; % all-call ori-scr
end
