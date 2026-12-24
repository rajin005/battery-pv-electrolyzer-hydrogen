%% Rebuild step 7: choose the charge-feedback strength on 4 calibration weeks
% Weeks: 1-7 Feb, May, Aug, Nov 2025. Electrolyzer 100 kW rated, 20 kW minimum.
% RULE, fixed before seeing results: among gains whose total charge-corrected H2 is within
% 2% of the best gain, take the one with the fewest hours below minimum load.
% Everything is saved in a new folder under ...\Hydrogen_Q1\Repo_runs (nothing overwritten).

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('weather.csv') && isfile('GH_v4.slx'), ...
    'Need Current Folder GH_rebuild containing GH_v4.slx and weather.csv.');
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
out   = fullfile(pwd, 'runs', ['step7_' stamp]);
mkdir(fullfile(out,'raw_10s'));  mkdir(fullfile(out,'hourly'));
diary(fullfile(out,'console_log.txt'));
copyfile([mfilename('fullpath') '.m'], out);
copyfile('GH_v4.slx', out);  copyfile('weather.csv', out);  copyfile('CHANGELOG.txt', out);
fprintf('MATLAB %s | step 7 | %s\n', version, stamp);
load_system('simulink')
opts = {'LookUnderMasks','all','FollowLinks','on'};

lines = readlines('weather.csv');
k = find(startsWith(lines,'-END HEADER-'),1);
W = readmatrix('weather.csv','NumHeaderLines',k+1);
assert(size(W,1)==8760 && all(W(:,5)>=0), 'Unexpected weather file.');

Vbus = 240;  Npar = 200;  Prated = 100;  Pmin = 20;  NDAYS = 7;
months = [2 5 8 11];
names  = ["PVonly","K500","K1000","K2000","K4000"];
Kv     = [0 500 1000 2000 4000];
rows = struct([]);

for mo = months
    i0 = find(W(:,2)==mo & W(:,3)==1 & W(:,4)==0, 1);
    assert(~isempty(i0), 'Week start not found.');
    M  = W(i0:i0+NDAYS*24-1, :);
    tW = [0; ((0:NDAYS*24-1)'*3600 + 1800); NDAYS*86400];
    GW = max([0; M(:,5); 0], 4/Npar);
    for n = 1:numel(names)
        tag = sprintf('m%02d_%s', mo, names(n));  tic
        try
            load_system('GH_v4')
            Battery.Qn = 7000; Battery.Qinit = 0.55*7000; Battery.Q1 = 0.5*7000; Battery.Rs = 0.018;
            I_vect_heat = [0 0 0 0];
            Ksoc = Kv(n);
            if n==1, Ilo = 0; Ihi = 0; Imax = 0;
            else,    Ilo = Pmin*1000/Vbus; Ihi = Prated*1000/Vbus; Imax = 700; end
            t_solar_profile = tW;  solar_profile = GW;
            sc = find_system('GH_v4',opts{:},'Name','Solar Cell');
            set_param(sc{1},'N_parallel',num2str(Npar))
            r1 = find_system('GH_v4',opts{:},'Name','Repeating Sequence1');
            set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
            set_param('GH_v4','SimscapeLogType','none')
            so = sim('GH_v4','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',NDAYS));
            close_system('GH_v4',0)
            L = so.get('logsout_GreenHydrogenMicrogrid');
            t = L.get('SOC').Values.Time;
            g = @(s) squeeze(L.get(s).Values.Data);
            pv = g('PSolar'); el = g('PElectrolyzer'); ps = g('PStorage'); soc = g('SOC'); h2 = g('mH2');
            assert(t(end) >= NDAYS*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);
            save(fullfile(out,'raw_10s',[tag '.mat']), 't','pv','el','ps','soc','h2')

            N = NDAYS*24;  idx = min(floor(t/3600)+1, N);
            hr = @(x) accumarray(idx, x, [N 1], @mean);
            at = @(x) interp1(t, x, (1:N)'*3600, 'previous', 'extrap');
            H = table(M(:,2),M(:,3),M(:,4),M(:,5), hr(pv), hr(el), hr(ps), at(soc), at(h2), ...
                'VariableNames',{'month','day','hour','GHI_Wm2','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_kg'});
            writetable(H, fullfile(out,'hourly',[tag '.csv']))

            % same electrolyzer rating for every case: power above Prated is curtailed
            dt  = [diff(t); 0]/3600;  dh = [diff(h2); 0];
            elc = min(el, Prated);
            dhc = dh .* elc ./ max(el, 1e-6);
            on  = elc >= 0.975*Pmin;
            corr = (soc(end)-soc(1))/100 * 7000*210/1000 * 0.95 / 63.65;
            r = struct('month',mo,'case_name',names(n),'Ksoc',Ksoc, ...
                'PV_kWh',sum(pv.*dt),'EL_kWh',sum(elc.*dt),'curtailed_kWh',sum((el-elc).*dt), ...
                'H2_uncapped_kg',h2(end),'H2_kg',sum(dhc),'H2_corrected_kg',sum(dhc)+corr, ...
                'H2_above_min_kg',sum(dhc(on)),'hours_below_min',sum(dt(~on)),'starts',sum(diff(on)==1), ...
                'SOC_start',soc(1),'SOC_end',soc(end),'SOC_min',min(soc),'SOC_max',max(soc),'run_s',toc);
            rows = [rows; r]; %#ok<AGROW>
            writetable(struct2table(rows,'AsArray',true), fullfile(out,'summary.csv'))
            fprintf('%-11s H2 %6.1f | corrected %6.1f | below-min %5.1f h | starts %d | SOC end %.1f\n', ...
                tag, r.H2_kg, r.H2_corrected_kg, r.hours_below_min, r.starts, r.SOC_end);
        catch ME
            bdclose all
            fprintf('%s FAILED: %s\n', tag, ME.message);
            for c = 1:numel(ME.cause), fprintf('  cause: %s\n', ME.cause{c}.message); end
        end
        clear so L pv el ps soc h2 t H
    end
end

%% Totals over the four weeks, then apply the rule
T = struct2table(rows,'AsArray',true);
G = groupsummary(T, {'case_name','Ksoc'}, 'sum', {'H2_corrected_kg','hours_below_min','starts','curtailed_kWh'});
disp(G);  writetable(G, fullfile(out,'totals.csv'))
C = G(G.Ksoc > 0 & G.GroupCount == numel(months), :);
if ~isempty(C)
    ok = C(C.sum_H2_corrected_kg >= 0.98*max(C.sum_H2_corrected_kg), :);
    [~,b] = min(ok.sum_hours_below_min);
    fprintf('\nCHOSEN by the rule: Ksoc = %d\n', ok.Ksoc(b));
end
diary off
zip([out '.zip'], out);
fprintf('\nSaved: %s.zip\n', out);
