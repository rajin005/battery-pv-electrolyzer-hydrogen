%% Step 17: DC bus voltage of the PV-only plant for one week in January and one in July 2025. About 3 minutes.
% Current Folder = GH_rebuild (needs GH_v4.slx and weather.csv). No model or earlier result is changed.
% PV-only uses the same settings as the step 8 and step 12 PV-only runs (battery controller off).
% The battery case was already logged in step 15, so it is not repeated here.

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('GH_v4.slx') && isfile('weather.csv'), ...
    'Current Folder must be GH_rebuild (with GH_v4.slx and weather.csv).');
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
out = fullfile(pwd, ['step17_' stamp]);  mkdir(out);
diary(fullfile(out,'console_log.txt'));
fprintf('MATLAB %s | step 17 | %s\n', version, stamp);
copyfile([mfilename('fullpath') '.m'], out);
load_system('simulink');  opts = {'LookUnderMasks','all','FollowLinks','on'};
lines = readlines('weather.csv');  k = find(startsWith(lines,'-END HEADER-'),1);
W = readmatrix('weather.csv','NumHeaderLines',k+1);
Npar = 200;

for mo = [1 7]
    M = W(W(:,2)==mo,:);  M = M(1:7*24,:);  N = size(M,1);  days = 7;
    tW = [0; ((0:N-1)'*3600 + 1800); days*86400];  GW = max([0; M(:,5); 0], 4/Npar);
    load_system('GH_v4')
    Battery.Qn = 7000; Battery.Qinit = 0.55*7000; Battery.Q1 = 0.5*7000; Battery.Rs = 0.018;
    I_vect_heat = [0 0 0 0];
    Ksoc = 0; Ilo = 0; Ihi = 0; Imax = 0;                 % PV only
    t_solar_profile = tW;  solar_profile = GW;
    sc = find_system('GH_v4',opts{:},'Name','Solar Cell');  set_param(sc{1},'N_parallel',num2str(Npar))
    r1 = find_system('GH_v4',opts{:},'Name','Repeating Sequence1');  set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
    set_param('GH_v4','SimscapeLogType','none')
    mx = find_system('GH_v4',opts{:},'Name','PBmux');  assert(numel(mx)==1,'PBmux not found');
    ph = get_param(mx{1},'PortHandles');
    ln = get_param(ph.Inport(2),'Line');  sp = get_param(ln,'SrcPortHandle');   % input 2 = bus voltage
    set_param(sp,'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName','PBin2');
    tic
    so = sim('GH_v4','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',days));
    close_system('GH_v4',0)
    L = so.get('logsout_GreenHydrogenMicrogrid');  t = L.get('SOC').Values.Time;
    g = @(s) squeeze(L.get(s).Values.Data);
    vb = L.get('PBin2').Values;
    V = interp1(vb.Time, squeeze(vb.Data), t, 'previous', 'extrap');
    pv = g('PSolar');  el = g('PElectrolyzer');
    assert(t(end) >= days*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);
    i = find(t > 60);  i = i(1:6:end);                    % one row per minute
    writetable(table(t(i)/3600, V(i), pv(i), el(i), 'VariableNames',{'hour','Vbus_V','PSolar_kW','PElec_kW'}), ...
        fullfile(out, sprintf('pvonly_week_m%02d.csv', mo)));
    fprintf('PV only, month %d (%.0f s) | bus V min %.1f mean %.1f max %.1f | time below 200 V: %.0f%%\n', ...
        mo, toc, min(V(i)), mean(V(i)), max(V(i)), 100*mean(V(i) < 200));
end
diary off
zip([out '.zip'], '*', out);
fprintf('\nSaved: %s.zip\n', out);
