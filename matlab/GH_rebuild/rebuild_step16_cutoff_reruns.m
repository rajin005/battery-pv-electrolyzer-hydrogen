%% Step 16: rerun every affected full-year case with GH_v5 (low-charge cut-off). About 6 hours.
% Run ONLY after rebuild_step15_cutoff_test.m shows four PASS lines.
% Current Folder = GH_rebuild (needs GH_v5.slx, weather.csv, weather_2024.csv).
% Safe to stop and start again: cases whose CSV already exists are skipped.
% Output goes to GH_rebuild\step16_cutoff. Earlier results are not touched.
%
% Not rerun, because they cannot change: PV-only (no battery), 2025 60 kW with 7000 Ah and
% 60 kW with 10500 Ah (their battery never falls to 20 %).

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('GH_v5.slx') && isfile('weather.csv') && isfile('weather_2024.csv'), ...
    'Current Folder must be GH_rebuild (with GH_v5.slx, weather.csv, weather_2024.csv).');

% year  name           kW   Ah     Rs (ohm)            aux      (most important first)
C = { 2025, 'B100',          100,  7000, 0.018,              0;    ...
      2024, 'B100',          100,  7000, 0.018,              0;    ...
      2025, 'B080',           80,  7000, 0.018,              0;    ...
      2025, 'B140',          140,  7000, 0.018,              0;    ...
      2024, 'B060',           60,  7000, 0.018,              0;    ...
      2024, 'B080',           80,  7000, 0.018,              0;    ...
      2025, 'B100_1750Ah',   100,  1750, 0.018*7000/1750,    0;    ...
      2025, 'B100_3500Ah',   100,  3500, 0.018*7000/3500,    0;    ...
      2025, 'B100_5250Ah',   100,  5250, 0.018*7000/5250,    0;    ...
      2025, 'B10500',        100, 10500, 0.018*7000/10500,   0;    ...
      2025, 'AUX2',          100,  7000, 0.018,              0.02; ...
      2025, 'AUX5',          100,  7000, 0.018,              0.05; ...
      2025, 'R003',          100,  7000, 0.003,              0;    ...
      2025, 'R00075',        100,  7000, 0.00075,            0;    ...
      2025, 'P060_AUX2',      60,  7000, 0.018,              0.02; ...
      2025, 'P060_AUX5',      60,  7000, 0.018,              0.05; ...
      2025, 'P080_AUX2',      80,  7000, 0.018,              0.02; ...
      2025, 'P080_AUX5',      80,  7000, 0.018,              0.05; ...
      2025, 'P140_AUX2',     140,  7000, 0.018,              0.02; ...
      2025, 'P140_AUX5',     140,  7000, 0.018,              0.05; ...
      2025, 'G060_3500',      60,  3500, 0.018*7000/3500,    0;    ...
      2025, 'G140_3500',     140,  3500, 0.018*7000/3500,    0;    ...
      2025, 'G140_10500',    140, 10500, 0.018*7000/10500,   0 };

out = fullfile(pwd, 'step16_cutoff');
for y = [2024 2025]
    d = fullfile(out, sprintf('hourly%d',y));  if ~isfolder(d), mkdir(d); end
end
diary(fullfile(out,'console_log.txt'));
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
fprintf('\nMATLAB %s | step 16 | %s\n', version, stamp);
copyfile([mfilename('fullpath') '.m'], out);  copyfile('GH_v5.slx', out);
load_system('simulink');  opts = {'LookUnderMasks','all','FollowLinks','on'};
Vbus = 240;  Npar = 200;  Ksoc0 = 2000;
failed = {};

for n = 1:size(C,1)
    yr = C{n,1};  name = C{n,2};  Pr = C{n,3};  Cap = C{n,4};  Rs = C{n,5};  a = C{n,6};
    csv = fullfile(out, sprintf('hourly%d',yr), [name '.csv']);
    if isfile(csv), fprintf('%d %s already done, skipped\n', yr, name); continue, end
    if yr == 2024, wf = 'weather_2024.csv'; else, wf = 'weather.csv'; end
    lines = readlines(wf);  k = find(startsWith(lines,'-END HEADER-'),1);
    W = readmatrix(wf,'NumHeaderLines',k+1);
    W = W(~(W(:,2)==2 & W(:,3)==29), :);                 % drop 29 Feb
    assert(size(W,1)==8760 && all(W(:,5)>=0), 'Unexpected weather file.');
    Q = 0.55*Cap;  Z = 0;  HH = table();  ok = true;
    for mo = 1:12
        M = W(W(:,2)==mo,:);  N = size(M,1);  days = N/24;
        tW = [0; ((0:N-1)'*3600 + 1800); days*86400];  GW = max([0; M(:,5); 0], 4/Npar);
        tic
        try
            load_system('GH_v5')
            Battery.Qn = Cap; Battery.Qinit = Q; Battery.Q1 = 0.5*Cap; Battery.Rs = Rs;
            I_vect_heat = [0 0 0 0];
            Ksoc = Ksoc0; Ilo = (0.2+a)*Pr*1000/Vbus; Ihi = (1+a)*Pr*1000/Vbus; Imax = 700;
            Ihold = 2; CutSOCon = 0.25; CutZ0 = Z;
            t_solar_profile = tW;  solar_profile = GW;
            sc = find_system('GH_v5',opts{:},'Name','Solar Cell');  set_param(sc{1},'N_parallel',num2str(Npar))
            r1 = find_system('GH_v5',opts{:},'Name','Repeating Sequence1');  set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
            set_param('GH_v5','SimscapeLogType','none')
            so = sim('GH_v5','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',days));
            close_system('GH_v5',0)
            L = so.get('logsout_GreenHydrogenMicrogrid');  t = L.get('SOC').Values.Time;
            g = @(s) squeeze(L.get(s).Values.Data);
            pv = g('PSolar'); el = g('PElectrolyzer'); ps = g('PStorage'); soc = g('SOC'); h2 = g('mH2');
            assert(t(end) >= days*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);
        catch ME
            bdclose all
            fprintf('%d %s month %d FAILED: %s\n', yr, name, mo, ME.message);
            for c = 1:numel(ME.cause), fprintf('  cause: %s\n', ME.cause{c}.message); end
            ok = false;  break
        end
        idx = min(floor(t/3600)+1, N);  hr = @(x) accumarray(idx, x, [N 1], @mean);
        at = @(x) interp1(t, x, (1:N)'*3600, 'previous', 'extrap');
        HH = [HH; table(M(:,2),M(:,3),M(:,4),M(:,5), hr(pv), hr(el), hr(ps), at(soc), at(h2), ...
            'VariableNames',{'month','day','hour','GHI_Wm2','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_month_kg'})]; %#ok<AGROW>
        Q = soc(end)/100*Cap;
        % carry the cut-off state into the next month
        i20 = find(soc <= 20, 1, 'last');  i25 = find(soc >= 25, 1, 'last');
        if ~isempty(i20) || ~isempty(i25), Z = double(max([0; i20]) > max([0; i25])); end
        fprintf('%d %-12s m%02d done in %3.0f s | SOC end %.1f min %.2f\n', yr, name, mo, toc, soc(end), min(soc));
    end
    if ok, writetable(HH, csv); fprintf('%d %s saved (%d of %d)\n', yr, name, n, size(C,1));
    else,  failed{end+1} = sprintf('%d %s', yr, name); %#ok<SAGROW>
    end
end

if isempty(failed), fprintf('\nAll cases done.\n');
else, fprintf('\nFAILED cases: %s\n', strjoin(failed, ', '));
end
diary off
z = fullfile(pwd, ['step16_cutoff_' stamp '_light.zip']);
zip(z, {'hourly2024','hourly2025','console_log.txt'}, out);
fprintf('Saved: %s\n', z);
