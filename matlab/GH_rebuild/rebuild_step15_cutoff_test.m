%% Step 15: build GH_v5 (low-charge cut-off) and test it on short weeks. About 5 minutes.
% GH_v4.slx is NOT changed. Current Folder = GH_rebuild (needs GH_v4.slx, weather.csv).
%
% What GH_v5 does differently (controller only, no new power components):
%   Cut-off starts when battery charge <= 20 %. It ends when charge >= 25 % (CutSOCon).
%   While cut off AND solar current < stack minimum-load current (Ilo):
%     all solar goes into the battery, and the stack gets only a small standby current
%     Ihold = 2 A (about 0.5 kW) that keeps the DC bus voltage up.
%   Otherwise the controller is exactly the old one.
% CutSOCon and Ihold are chosen values (assumptions). They must be stated in the paper.

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild') && isfile('GH_v4.slx') && isfile('weather.csv'), ...
    'Current Folder must be GH_rebuild (with GH_v4.slx and weather.csv).');
load_system('simulink');  opts = {'LookUnderMasks','all','FollowLinks','on'};

%% A. Build GH_v5 once
if isfile('GH_v5.slx')
    fprintf('GH_v5.slx already exists, using it. Delete it to rebuild.\n');
else
    load_system('GH_v4')
    g = find_system('GH_v4',opts{:},'Name','SOCgate');  assert(numel(g)==1,'SOCgate not found');
    sys = get_param(g{1},'Parent');
    cm = get_param([sys '/Cmux'],'PortHandles');
    er = get_param([sys '/Err'],'PortHandles');
    q    = get_param(get_param(cm.Inport(2),'Line'),'SrcPortHandle');   % battery charge, Ah
    isun = get_param(get_param(er.Inport(2),'Line'),'SrcPortHandle');   % solar current, A
    add_block('simulink/Signal Routing/Mux',[sys '/CutMux'],'Inputs','2');
    add_block('simulink/User-Defined Functions/Fcn',[sys '/CutLatch'], 'Expr', ...
        '((u(1)<=0.2*Battery.Qn) + (u(2)>0.5)*(u(1)<CutSOCon*Battery.Qn)) > 0.5');
    add_block('simulink/Discrete/Unit Delay',[sys '/CutMem'],'InitialCondition','CutZ0','SampleTime','Ts');
    set_param([sys '/Cmux'],'Inputs','4');
    cm = get_param([sys '/Cmux'],'PortHandles');
    mx = get_param([sys '/CutMux'],'PortHandles');
    lf = get_param([sys '/CutLatch'],'PortHandles');
    md = get_param([sys '/CutMem'],'PortHandles');
    ar = {'autorouting','on'};
    add_line(sys, q,             mx.Inport(1), ar{:});
    add_line(sys, md.Outport(1), mx.Inport(2), ar{:});
    add_line(sys, mx.Outport(1), lf.Inport(1), ar{:});
    add_line(sys, lf.Outport(1), md.Inport(1), ar{:});
    add_line(sys, isun,          cm.Inport(3), ar{:});
    add_line(sys, lf.Outport(1), cm.Inport(4), ar{:});
    % inputs of SOCgate: u(1) current request, u(2) charge, u(3) solar current, u(4) cut-off flag
    cut = '((u(4)>0.5)*(u(3)<Ilo))';
    old = '(u(1)*((u(1)>0)*(u(2)>0.2*Battery.Qn) + (u(1)<=0)*(u(2)<0.9*Battery.Qn)))';
    set_param([sys '/SOCgate'],'Expr',[cut '*(Ihold - u(3)) + (1 - ' cut ')*' old]);
    save_system('GH_v4','GH_v5');  close_system('GH_v5',0)
    fid = fopen('CHANGELOG.txt','a');
    fprintf(fid,'%s | GH_v5 | low-charge cut-off (20%% off, 25%% back) with 2 A standby current\n',char(datetime('now')));
    fclose(fid);
    fprintf('GH_v5.slx built.\n');
end

%% B. Test runs: old and new model on the same weeks
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
out = fullfile(pwd, ['step15_' stamp]);  mkdir(out);
diary(fullfile(out,'console_log.txt'));
fprintf('MATLAB %s | step 15 | %s\n', version, stamp);
copyfile([mfilename('fullpath') '.m'], out);
lines = readlines('weather.csv');  k = find(startsWith(lines,'-END HEADER-'),1);
W = readmatrix('weather.csv','NumHeaderLines',k+1);
Vbus = 240;  Npar = 200;  Pr = 100;
%        model    month  Ah
T = { 'GH_v4', 1, 7000;   'GH_v5', 1, 7000; ...     % week with the old bus collapse
      'GH_v4', 7, 7000;   'GH_v5', 7, 7000; ...     % week that never reaches 20 %: must not change
      'GH_v4', 1, 1750;   'GH_v5', 1, 1750 };       % smallest battery: hardest case
R = cell(size(T,1),1);
for n = 1:size(T,1)
    mdl = T{n,1};  mo = T{n,2};  Cap = T{n,3};
    M = W(W(:,2)==mo,:);  M = M(1:7*24,:);  N = size(M,1);  days = 7;
    tW = [0; ((0:N-1)'*3600 + 1800); days*86400];  GW = max([0; M(:,5); 0], 4/Npar);
    load_system(mdl)
    Battery.Qn = Cap; Battery.Qinit = 0.55*Cap; Battery.Q1 = 0.5*Cap; Battery.Rs = 0.018*7000/Cap;
    I_vect_heat = [0 0 0 0];
    Ksoc = 2000; Ilo = 0.2*Pr*1000/Vbus; Ihi = Pr*1000/Vbus; Imax = 700;
    Ihold = 2; CutSOCon = 0.25; CutZ0 = 0;
    t_solar_profile = tW;  solar_profile = GW;
    sc = find_system(mdl,opts{:},'Name','Solar Cell');  set_param(sc{1},'N_parallel',num2str(Npar))
    r1 = find_system(mdl,opts{:},'Name','Repeating Sequence1');  set_param(r1{1},'rep_seq_y','[1 1 1 1 1 1]')
    set_param(mdl,'SimscapeLogType','none')
    mx = find_system(mdl,opts{:},'Name','PBmux');  assert(numel(mx)==1,'PBmux not found');
    ph = get_param(mx{1},'PortHandles');
    for p = [2 3]
        ln = get_param(ph.Inport(p),'Line');  sp = get_param(ln,'SrcPortHandle');
        set_param(sp,'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName',sprintf('PBin%d',p));
    end
    tic
    so = sim(mdl,'ReturnWorkspaceOutputs','on','StopTime',sprintf('%d*86400',days));
    close_system(mdl,0)
    L = so.get('logsout_GreenHydrogenMicrogrid');  t = L.get('SOC').Values.Time;
    g = @(s) squeeze(L.get(s).Values.Data);
    S = struct('t',t,'pv',g('PSolar'),'el',g('PElectrolyzer'),'ps',g('PStorage'),'soc',g('SOC'));
    vb = L.get('PBin2').Values;  va = L.get('PBin3').Values;
    S.vbus = interp1(vb.Time, squeeze(vb.Data), t, 'previous', 'extrap');
    S.vbat = interp1(va.Time, squeeze(va.Data), t, 'previous', 'extrap');
    R{n} = S;
    assert(t(end) >= days*86400-20, 'Run stopped early at %.1f days.', t(end)/86400);
    keep = t > 60;  dt = [diff(t); 0]/3600;  on = S.el >= 19.5;
    fprintf(['%s month %d %4d Ah (%.0f s) | bus V min %.1f max %.1f | SOC min %.2f max %.2f\n' ...
             '    stack: %.0f kWh, off %.1f h, on/off switches %d\n'], mdl, mo, Cap, toc, ...
             min(S.vbus(keep)), max(S.vbus(keep)), min(S.soc(keep)), max(S.soc(keep)), ...
             sum(S.el.*dt), sum(dt(keep & ~on)), sum(abs(diff(on(keep)))));
    i = find(keep);  i = i(1:6:end);                       % one row per minute
    writetable(table(t(i)/3600, S.vbus(i), S.vbat(i), S.pv(i), S.el(i), S.ps(i), S.soc(i), ...
        'VariableNames',{'hour','Vbus_V','Vbattery_V','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct'}), ...
        fullfile(out, sprintf('week_%s_m%02d_%dAh.csv', mdl, mo, Cap)));
end

%% C. Pass / fail
k2 = R{2}.t > 60;  k6 = R{6}.t > 60;
a = R{3};  b = R{4};
same = numel(a.t)==numel(b.t) && max(abs(a.el-b.el)) < 0.05 && max(abs(a.soc-b.soc)) < 0.01;
res = {'FAIL','PASS'};
fprintf('\n%s  new model, January: bus voltage stays above 200 V (min %.1f)\n', res{1+(min(R{2}.vbus(k2))>200)}, min(R{2}.vbus(k2)));
fprintf('%s  new model, January, 1750 Ah: bus voltage stays above 200 V (min %.1f)\n', res{1+(min(R{6}.vbus(k6))>200)}, min(R{6}.vbus(k6)));
fprintf('%s  July week is unchanged by the new controller\n', res{1+same});
fprintf('%s  1750 Ah: charge stays above 17 %% (min %.2f)\n', res{1+(min(R{6}.soc(k6))>17)}, min(R{6}.soc(k6)));
diary off
zip([out '.zip'], '*', out);
fprintf('\nSaved: %s.zip\nIf all four say PASS, run rebuild_step16_cutoff_reruns.m next.\n', out);
