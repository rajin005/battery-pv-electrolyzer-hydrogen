%% Rebuild step 5: real weather (NASA POWER, Dhaka 2025), three cases
% Current Folder = GH_rebuild, with weather.csv in it.
% Default is a 7-day PILOT. For the full year type:  NDAYS = 365; rebuild_step5_weather
%   PVonly : battery disabled
%   Const  : battery holds electrolyzer side at a constant power
%   Band   : electrolyzer follows the sun between Pmin and Pmax; battery covers the rest

bdclose all; clearvars -except NDAYS; clc
if ~exist('NDAYS','var'), NDAYS = 7; end
assert(endsWith(pwd,'GH_rebuild') && isfile('weather.csv') && isfile('GH_v2.slx'), ...
    'Need Current Folder GH_rebuild containing GH_v2.slx and weather.csv.');
load_system('simulink')
opts = {'LookUnderMasks','all','FollowLinks','on'};

%% A. Build GH_v3 once: constant setpoint becomes a band on the solar current
if ~isfile('GH_v3.slx')
    load_system('GH_v2')
    er  = find_system('GH_v2',opts{:},'Name','Err');   er = er{1};
    sys = get_param(er,'Parent');
    ph  = get_param(er,'PortHandles');
    delete_line(get_param(ph.Inport(1),'Line'));  delete_block([sys '/Iset'])
    src = get_param(get_param(ph.Inport(2),'Line'),'SrcPortHandle');
    add_block('simulink/Discontinuities/Saturation',[sys '/Band'],'UpperLimit','Ihi','LowerLimit','Ilo');
    b = get_param([sys '/Band'],'PortHandles');
    add_line(sys,src,b.Inport(1),'autorouting','on');
    add_line(sys,b.Outport(1),ph.Inport(1),'autorouting','on');
    save_system('GH_v2','GH_v3');  close_system('GH_v3',0)
    fid=fopen('CHANGELOG.txt','a');
    fprintf(fid,'%s | GH_v3 | electrolyzer-side setpoint = solar current limited to [Ilo, Ihi]\n',char(datetime('now')));
    fclose(fid);
end

%% B. Weather
lines = readlines('weather.csv');
k = find(startsWith(lines,'-END HEADER-'),1);
M = readmatrix('weather.csv','NumHeaderLines',k+1);        % YEAR MO DY HR GHI T2M
assert(size(M,1)==8760 && all(M(:,5)>=0), 'Unexpected weather file.');
M = M(1:NDAYS*24,:);
tW = [0; ((0:NDAYS*24-1)'*3600 + 1800); NDAYS*86400];      % hourly value placed mid-hour
GW = max([0; M(:,5); 0], 4/200);   % night floor: exact zero crashes the PV converter.
                                   % Same night photocurrent as the MathWorks profile (4 into 1 string)

%% C. Cases.  Electrolyzer design assumptions (need sources): rated 100 kW, minimum 20 kW
Vbus = 240;  Npar = 200;
cases = {'PVonly','Const','Band'};
P_lo  = [0   36  20];          % kW  (Const: about the yearly mean power available)
P_hi  = [0   36  100];         % kW
Imx   = [0   700 700];         % A
for n = 1:3
    tic
    load_system('GH_v3')
    Battery.Qn = 7000; Battery.Qinit = 0.55*7000; Battery.Q1 = 0.5*7000; Battery.Rs = 0.018;
    I_vect_heat = [0 0 0 0];
    Ilo = P_lo(n)*1000/Vbus;  Ihi = P_hi(n)*1000/Vbus;  Imax = Imx(n);
    t_solar_profile = tW;  solar_profile = GW;
    sc = find_system('GH_v3',opts{:},'Name','Solar Cell');
    set_param(sc{1},'N_parallel',num2str(Npar))
    r1 = find_system('GH_v3',opts{:},'Name','Repeating Sequence1');
    set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')            % remove the 0.8/1.0/0.9 multiplier
    set_param('GH_v3','SimscapeLogType','none')
    out = sim('GH_v3','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',NDAYS));
    close_system('GH_v3',0)
    L = out.get('logsout_GreenHydrogenMicrogrid');
    t = L.get('SOC').Values.Time;
    g = @(s) squeeze(L.get(s).Values.Data);
    pv = g('PSolar'); el = g('PElectrolyzer'); ps = g('PStorage'); soc = g('SOC'); h2 = g('mH2');
    assert(t(end) >= NDAYS*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);

    N = NDAYS*24;  idx = min(floor(t/3600)+1, N);
    hr = @(x) accumarray(idx, x, [N 1], @mean);
    at = @(x) interp1(t, x, (1:N)'*3600, 'previous', 'extrap');
    H = table(M(:,2),M(:,3),M(:,4),M(:,5),M(:,6), hr(pv), hr(el), hr(ps), at(soc), at(h2), ...
        'VariableNames',{'month','day','hour','GHI_Wm2','T2M_C','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_kg'});
    writetable(H, sprintf('hourly_%s_%dd.csv',cases{n},NDAYS))

    dt = [diff(t); 0]/3600;
    fprintf(['\n%s | %d days | run time %.0f s\n  PV %.0f kWh (peak %.0f kW) | electrolyzer %.0f kWh | H2 %.1f kg\n' ...
        '  SOC %.1f -> %.1f (min %.1f max %.1f)\n  hours below 20 kW: %.0f | electrolyzer peak %.0f kW\n'], ...
        cases{n}, NDAYS, toc, sum(pv.*dt), max(pv), sum(el.*dt), h2(end), soc(1), soc(end), ...
        min(soc), max(soc), sum(dt(el<19.5)), max(el));
    clear out L pv el ps soc h2 t H
end
fprintf('\nSunlight used: %.1f kWh/m2\n', sum(M(:,5))/1000);
