%% Rebuild step 12: SECOND YEAR (2024), PV-only and 100 kW battery case, for out-of-year testing
% Ksoc = 2000 (chosen in step 7). Minimum load = 20% of rating (assumption).
% Simulated month by month; battery charge is carried from one month to the next.
% PV-only is simulated once and limited to each rating afterwards (surplus = curtailed).

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('weather_2024.csv') && isfile('GH_v4.slx'), ...
    'Need Current Folder GH_rebuild containing GH_v4.slx and weather.csv.');
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
out   = fullfile(pwd, ['step12_2024_' stamp]);
mkdir(fullfile(out,'raw_10s'));  mkdir(fullfile(out,'hourly'));
diary(fullfile(out,'console_log.txt'));
copyfile([mfilename('fullpath') '.m'], out);
copyfile('GH_v4.slx', out);  copyfile('weather_2024.csv', out);  copyfile('CHANGELOG.txt', out);
fprintf('MATLAB %s | step 8 | %s\n', version, stamp);
load_system('simulink')
opts = {'LookUnderMasks','all','FollowLinks','on'};

lines = readlines('weather_2024.csv');
k = find(startsWith(lines,'-END HEADER-'),1);
W = readmatrix('weather_2024.csv','NumHeaderLines',k+1);
W = W(~(W(:,2)==2 & W(:,3)==29), :);          % 2024 is a leap year: drop 29 Feb so every month has its usual length (8760 rows)
assert(size(W,1)==8760 && all(W(:,5)>=0), 'Unexpected weather file.');

Vbus = 240;  Npar = 200;  Ksoc0 = 2000;  calMonths = [2 5 8 11];
sizes = 100;                        % kW
names = ["PVonly","B100"];
rating = [0 100];
rows = struct([]);

for n = 1:numel(names)
    Q = 0.55*7000;                               % battery charge, Ah
    A = struct('pv',[],'el',[],'soc',[],'dt',[],'dh',[],'head',[],'cal',[]);
    HH = table();  okCase = true;
    for mo = 1:12
        M  = W(W(:,2)==mo, :);  N = size(M,1);  days = N/24;
        tW = [0; ((0:N-1)'*3600 + 1800); days*86400];
        GW = max([0; M(:,5); 0], 4/Npar);
        tag = sprintf('%s_m%02d', names(n), mo);  tic
        try
            load_system('GH_v4')
            Battery.Qn = 7000; Battery.Qinit = Q; Battery.Q1 = 0.5*7000; Battery.Rs = 0.018;
            I_vect_heat = [0 0 0 0];
            if n==1, Ksoc = 0; Ilo = 0; Ihi = 0; Imax = 0;
            else, Ksoc = Ksoc0; Ilo = 0.2*rating(n)*1000/Vbus; Ihi = rating(n)*1000/Vbus; Imax = 700; end
            t_solar_profile = tW;  solar_profile = GW;
            sc = find_system('GH_v4',opts{:},'Name','Solar Cell');
            set_param(sc{1},'N_parallel',num2str(Npar))
            r1 = find_system('GH_v4',opts{:},'Name','Repeating Sequence1');
            set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
            set_param('GH_v4','SimscapeLogType','none')
            so = sim('GH_v4','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',days));
            close_system('GH_v4',0)
            L = so.get('logsout_GreenHydrogenMicrogrid');
            t = L.get('SOC').Values.Time;
            g = @(s) squeeze(L.get(s).Values.Data);
            pv = g('PSolar'); el = g('PElectrolyzer'); ps = g('PStorage'); soc = g('SOC'); h2 = g('mH2');
            assert(t(end) >= days*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);
        catch ME
            bdclose all
            fprintf('%s FAILED: %s\n', tag, ME.message);
            for c = 1:numel(ME.cause), fprintf('  cause: %s\n', ME.cause{c}.message); end
            okCase = false;  break
        end
        save(fullfile(out,'raw_10s',[tag '.mat']), 't','pv','el','ps','soc','h2')
        idx = min(floor(t/3600)+1, N);
        hr = @(x) accumarray(idx, x, [N 1], @mean);
        at = @(x) interp1(t, x, (1:N)'*3600, 'previous', 'extrap');
        HH = [HH; table(M(:,2),M(:,3),M(:,4),M(:,5), hr(pv), hr(el), hr(ps), at(soc), at(h2), ...
            'VariableNames',{'month','day','hour','GHI_Wm2','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_month_kg'})]; %#ok<AGROW>
        ns = numel(t);
        A.pv = [A.pv; pv];  A.el = [A.el; el];  A.soc = [A.soc; soc];
        A.dt = [A.dt; [diff(t); 0]/3600];  A.dh = [A.dh; [diff(h2); 0]];
        A.head = [A.head; (1:ns)' <= 6];                       % first minute of each month
        A.cal  = [A.cal; ismember(mo,calMonths) & t < 7*86400];
        Q = soc(end)/100*7000;
        fprintf('%-12s done in %3.0f s | H2 %.1f kg | SOC end %.1f\n', tag, toc, h2(end), soc(end));
        clear so L t pv el ps soc h2
    end
    if ~okCase, continue, end
    writetable(HH, fullfile(out,'hourly',[char(names(n)) '.csv']))

    if n==1, list = sizes; else, list = rating(n); end
    for Pr = list
        elc = min(A.el, Pr);
        dhc = A.dh .* elc ./ max(A.el, 1e-6);
        on  = elc >= 0.975*0.2*Pr;
        % ignore the start-up samples of each month when counting stops and starts
        keep = ~A.head;  onk = on(keep);
        corr = (A.soc(end)-55)/100 * 7000*210/1000 * 0.95 / 63.65;
        r = struct('rating_kW',Pr,'case_name',names(n), ...
            'PV_kWh',sum(A.pv.*A.dt),'EL_kWh',sum(elc.*A.dt),'curtailed_kWh',sum((A.el-elc).*A.dt), ...
            'H2_kg',sum(dhc),'H2_corrected_kg',sum(dhc)+corr, ...
            'H2_excl_calib_weeks_kg',sum(dhc(~A.cal)), ...
            'H2_above_min_kg',sum(dhc(on)),'hours_below_min',sum(A.dt(keep & ~on)), ...
            'starts',sum(diff(onk)==1),'SOC_end',A.soc(end),'SOC_min',min(A.soc(keep)),'SOC_max',max(A.soc));
        rows = [rows; r]; %#ok<AGROW>
        writetable(struct2table(rows,'AsArray',true), fullfile(out,'summary.csv'))
    end
end

fprintf('\n');  disp(struct2table(rows,'AsArray',true))
diary off
zip([out '_light.zip'], {'hourly','summary.csv','console_log.txt'}, out);
fprintf('\nSaved: %s_light.zip\nFull 10-second data stays in: %s\n', out, out);
