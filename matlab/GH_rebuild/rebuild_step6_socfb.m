%% Rebuild step 6: band control with battery charge-level (SOC) feedback
% Setpoint current = solar current + Ksoc*(SOC - 0.55), limited to [Ilo, Ihi].
% Battery low  -> electrolyzer takes less than the sun gives, battery recharges.
% Battery high -> electrolyzer takes more.
% Current Folder = GH_rebuild (needs GH_v3.slx and weather.csv). Full year: NDAYS = 365;

bdclose all; clearvars -except NDAYS; clc
if ~exist('NDAYS','var'), NDAYS = 7; end
assert(endsWith(pwd,'GH_rebuild') && isfile('weather.csv') && isfile('GH_v3.slx'), ...
    'Need Current Folder GH_rebuild containing GH_v3.slx and weather.csv.');
load_system('simulink')
opts = {'LookUnderMasks','all','FollowLinks','on'};

%% A. Build GH_v4 once
if ~isfile('GH_v4.slx')
    load_system('GH_v3')
    b   = find_system('GH_v3',opts{:},'Name','Band');  b = b{1};
    sys = get_param(b,'Parent');
    pb  = get_param(b,'PortHandles');
    ln  = get_param(pb.Inport(1),'Line');   sun = get_param(ln,'SrcPortHandle');  delete_line(ln)
    cm  = get_param([sys '/Cmux'],'PortHandles');
    q   = get_param(get_param(cm.Inport(2),'Line'),'SrcPortHandle');     % battery charge, Ah
    add_block('simulink/Signal Routing/Mux',[sys '/FBmux'],'Inputs','2');
    add_block('simulink/User-Defined Functions/Fcn',[sys '/SOCfb'], ...
        'Expr','u(1) + Ksoc*(u(2)/Battery.Qn - 0.55)');
    m = get_param([sys '/FBmux'],'PortHandles');  f = get_param([sys '/SOCfb'],'PortHandles');
    add_line(sys,sun,m.Inport(1),'autorouting','on');
    add_line(sys,q,m.Inport(2),'autorouting','on');
    add_line(sys,m.Outport(1),f.Inport(1),'autorouting','on');
    add_line(sys,f.Outport(1),pb.Inport(1),'autorouting','on');
    save_system('GH_v3','GH_v4');  close_system('GH_v4',0)
    fid=fopen('CHANGELOG.txt','a');
    fprintf(fid,'%s | GH_v4 | SOC feedback added to band setpoint\n',char(datetime('now')));
    fclose(fid);
end

%% B. Weather (same as step 5)
lines = readlines('weather.csv');
k = find(startsWith(lines,'-END HEADER-'),1);
M = readmatrix('weather.csv','NumHeaderLines',k+1);
assert(size(M,1)==8760 && all(M(:,5)>=0), 'Unexpected weather file.');
M = M(1:NDAYS*24,:);
tW = [0; ((0:NDAYS*24-1)'*3600 + 1800); NDAYS*86400];
GW = max([0; M(:,5); 0], 4/200);

%% C. Cases
Vbus = 240;  Npar = 200;
cases = {'PVonly','FB500','FB1000','FB2000'};
Kv    = [0 500 1000 2000];        % A per unit SOC
for n = 1:4
    tic
    load_system('GH_v4')
    Battery.Qn = 7000; Battery.Qinit = 0.55*7000; Battery.Q1 = 0.5*7000; Battery.Rs = 0.018;
    I_vect_heat = [0 0 0 0];
    Ksoc = Kv(n);
    if n==1, Ilo = 0; Ihi = 0; Imax = 0;
    else,    Ilo = 20e3/Vbus; Ihi = 100e3/Vbus; Imax = 700; end
    t_solar_profile = tW;  solar_profile = GW;
    sc = find_system('GH_v4',opts{:},'Name','Solar Cell');
    set_param(sc{1},'N_parallel',num2str(Npar))
    r1 = find_system('GH_v4',opts{:},'Name','Repeating Sequence1');
    set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
    set_param('GH_v4','SimscapeLogType','none')
    out = sim('GH_v4','ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',NDAYS));
    close_system('GH_v4',0)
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
    on = el >= 19.5;                                  % at or above minimum load
    dh = [diff(h2); 0];
    % credit or debit the energy left in the battery (approx.: 210 V, 0.95, 63.65 kWh/kg)
    corr = (soc(end)-soc(1))/100 * 7000*210/1000 * 0.95 / 63.65;
    fprintf(['\n%s | %d days | %.0f s\n  H2 %.1f kg raw | %.1f kg charge-corrected | %.1f kg made above min load\n' ...
        '  SOC %.1f -> %.1f (min %.1f max %.1f)\n  hours below 20 kW: %.0f | starts: %d | electrolyzer peak %.0f kW\n'], ...
        cases{n}, NDAYS, toc, h2(end), h2(end)+corr, sum(dh(on)), soc(1), soc(end), min(soc), max(soc), ...
        sum(dt(~on)), sum(diff(on)==1), max(el));
    clear out L pv el ps soc h2 t H
end
