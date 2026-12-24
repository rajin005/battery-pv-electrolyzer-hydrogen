%% Rebuild step 14: the last extra runs. Full year 2025, Ksoc = 2000, battery charge carried month to month.
% Same model, controller and settings as step 8, 9 and 10. Each case is one full year, about 15 min on your PC.
% Order = priority. Each case writes its own CSV as soon as it finishes, so you can stop at any time and keep what is done.
%
%   Group 1 (1 run)  : B10500     100 kW, 10,500 Ah, no auxiliary load        -> completes the F18 battery-size curve
%   Group 2 (6 runs) : P060/P080/P140 with auxiliary load 2% and 5% of rating -> exact auxiliary results for T10 (100 kW is done)
%   Group 3 (4 runs) : size and rating grid points still missing              -> optional 3 by 3 map for F30
%                      (ratings 60, 100, 140 kW by sizes 3500, 7000, 10500 Ah; the other five points already exist)
%
% Auxiliary load is put in as in step 10: the controller band moves up by the load,
%   Ilo = (0.20+a)*P/Vbus,  Ihi = (1+a)*P/Vbus.  Stack power for hydrogen = PElec - a*P (done later, in post-processing).
% Battery series resistance scales as Rs = 0.018*7000/Ah (same rule as the earlier size runs).
% Run with Current Folder = GH_rebuild (needs GH_v4.slx, weather.csv). Edit 'which' to run fewer cases.
bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('weather.csv') && isfile('GH_v4.slx'), 'Current Folder must be GH_rebuild.');

% name      rating_kW  capacity_Ah  aux_fraction
C = { 'B10500',      100, 10500, 0.00; ...
      'P060_AUX2',    60,  7000, 0.02; ...
      'P060_AUX5',    60,  7000, 0.05; ...
      'P080_AUX2',    80,  7000, 0.02; ...
      'P080_AUX5',    80,  7000, 0.05; ...
      'P140_AUX2',   140,  7000, 0.02; ...
      'P140_AUX5',   140,  7000, 0.05; ...
      'G060_3500',    60,  3500, 0.00; ...
      'G140_3500',   140,  3500, 0.00; ...
      'G060_10500',   60, 10500, 0.00; ...
      'G140_10500',  140, 10500, 0.00 };
which = C(:,1)';            % all 11 cases, about 2.75 h. Example for group 1 only: which = {'B10500'};

stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
out = fullfile(pwd, ['step14_' stamp]);  mkdir(fullfile(out,'hourly'));
diary(fullfile(out,'console_log.txt'));
copyfile([mfilename('fullpath') '.m'], out);  copyfile('GH_v4.slx', out);  copyfile('weather.csv', out);
fprintf('MATLAB %s | step 14 | %s\n', version, stamp);
load_system('simulink');  opts = {'LookUnderMasks','all','FollowLinks','on'};
lines = readlines('weather.csv');  k = find(startsWith(lines,'-END HEADER-'),1);
W = readmatrix('weather.csv','NumHeaderLines',k+1);  assert(size(W,1)==8760 && all(W(:,5)>=0));
Vbus = 240;  Npar = 200;  Ksoc0 = 2000;
for n = 1:numel(which)
    row = find(strcmp(C(:,1), which{n}));  name = C{row,1};  Pr = C{row,2};  Cap = C{row,3};  a = C{row,4};
    Rs = 0.018*7000/Cap;
    Q = 0.55*Cap;  HH = table();  ok = true;
    for mo = 1:12
        M = W(W(:,2)==mo,:);  N = size(M,1);  days = N/24;
        tW = [0; ((0:N-1)'*3600 + 1800); days*86400];  GW = max([0; M(:,5); 0], 4/Npar);
        tic
        try
            load_system('GH_v4')
            Battery.Qn = Cap; Battery.Qinit = Q; Battery.Q1 = 0.5*Cap; Battery.Rs = Rs;
            I_vect_heat = [0 0 0 0];
            Ksoc = Ksoc0; Ilo = (0.2+a)*Pr*1000/Vbus; Ihi = (1+a)*Pr*1000/Vbus; Imax = 700;
            t_solar_profile = tW;  solar_profile = GW;
            sc = find_system('GH_v4',opts{:},'Name','Solar Cell');  set_param(sc{1},'N_parallel',num2str(Npar))
            r1 = find_system('GH_v4',opts{:},'Name','Repeating Sequence1');  set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
            set_param('GH_v4','SimscapeLogType','none')
            so = sim('GH_v4','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',days));
            close_system('GH_v4',0)
            L = so.get('logsout_GreenHydrogenMicrogrid');  t = L.get('SOC').Values.Time;
            g = @(s) squeeze(L.get(s).Values.Data);
            pv = g('PSolar'); el = g('PElectrolyzer'); ps = g('PStorage'); soc = g('SOC'); h2 = g('mH2');
            assert(t(end) >= days*86400-20);
        catch ME
            bdclose all;  fprintf('%s m%02d FAILED: %s\n', name, mo, ME.message);  ok = false;  break
        end
        idx = min(floor(t/3600)+1, N);  hr = @(x) accumarray(idx, x, [N 1], @mean);
        at = @(x) interp1(t, x, (1:N)'*3600, 'previous', 'extrap');
        HH = [HH; table(M(:,2),M(:,3),M(:,4),M(:,5), hr(pv), hr(el), hr(ps), at(soc), at(h2), ...
            'VariableNames',{'month','day','hour','GHI_Wm2','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_month_kg'})]; %#ok<AGROW>
        Q = soc(end)/100*Cap;
        fprintf('%-11s m%02d done in %3.0f s | H2 %.1f kg | SOC end %.1f\n', name, mo, toc, h2(end), soc(end));
    end
    if ok, writetable(HH, fullfile(out,'hourly',[name '.csv'])); fprintf('%s saved\n', name); end
end
diary off
zip([out '_light.zip'], {'hourly','console_log.txt'}, out);
fprintf('\nSaved: %s_light.zip\n', out);
