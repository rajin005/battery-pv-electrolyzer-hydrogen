%% Rebuild step 4: build the new model (GH_v2) and run PV-only vs PV+battery, 3 days
% Run with the Current Folder set to GH_rebuild. GreenHydrogenMicrogrid.slx is not changed.
% Controller: hold total bus current at Iset.  Iref = Iset - Isolar  (+ discharge, - charge)
%             limited to +/-Imax, no charging above 90% SOC, no discharging below 20% SOC.
% Iset is adjusted until SOC at the end equals SOC at the start (energy neutrality).

bdclose all; clear; clc
assert(endsWith(pwd,'GH_rebuild'), 'Set the Current Folder to GH_rebuild first.');
load_system('simulink')
base = 'GreenHydrogenMicrogrid';  new = 'GH_v2';
opts = {'LookUnderMasks','all','FollowLinks','on'};

%% A. Build GH_v2 once
if ~isfile([new '.slx'])
    load_system(base)
    lut  = find_system(base,opts{:},'BlockType','Lookup_n-D');  lut = lut(contains(lut,'Iref'));
    conv = find_system(base,opts{:},'RegExp','on','Name','DC-DC');
    conv = conv(~cellfun(@isempty,regexp(conv,'Energy\s*storage')));
    lut = lut{1};  conv = conv{1};  sys = get_param(conv,'Parent');
    kids = find_system(sys,opts{:},'SearchDepth',1);  kids = kids(~strcmp(kids,sys));
    nm = regexprep(get_param(kids,'Name'),'\s+',' ');
    pick = @(n) kids{strcmp(nm,n)};
    vBus = pick('sensing voltage1'); vBatt = pick('sensing voltage'); s2ps = pick('Simulink-PS Converter');
    stp  = find_system(sys,opts{:},'SearchDepth',1,'RegExp','on','Name','Compare');
    cs   = find_system(base,opts{:},'RegExp','on','Name','^Current\s*Source$');
    H = @(b) get_param(b,'PortHandles');
    w = @(a,b) add_line(sys,a,b,'autorouting','on');

    % --- controller replaces the lookup table ---
    ph = H(lut);  src = zeros(1,2);
    for k = 1:2
        ln = get_param(ph.Inport(k),'Line');  src(k) = get_param(ln,'SrcPortHandle');  delete_line(ln)
    end
    delete_line(get_param(ph.Outport(1),'Line'));  delete_block(lut)
    add_block('simulink/Sources/Constant',[sys '/Iset'],'Value','Iset');
    add_block('simulink/Math Operations/Sum',[sys '/Err'],'Inputs','+-');
    add_block('simulink/Discontinuities/Saturation',[sys '/Ilim'],'UpperLimit','Imax','LowerLimit','-Imax');
    add_block('simulink/Signal Routing/Mux',[sys '/Cmux'],'Inputs','2');
    add_block('simulink/User-Defined Functions/Fcn',[sys '/SOCgate'],'Expr', ...
        'u(1)*((u(1)>0)*(u(2)>0.2*Battery.Qn) + (u(1)<=0)*(u(2)<0.9*Battery.Qn))');
    k1=H([sys '/Iset']); er=H([sys '/Err']); li=H([sys '/Ilim']); cm=H([sys '/Cmux']); g=H([sys '/SOCgate']);
    w(k1.Outport(1),er.Inport(1));  w(src(1),er.Inport(2));  w(er.Outport(1),li.Inport(1));
    w(li.Outport(1),cm.Inport(1));  w(src(2),cm.Inport(2));  w(cm.Outport(1),g.Inport(1));
    iref = g.Outport(1);
    set_param(iref,'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName','IrefCmd')

    % --- bidirectional power-balance converter (tested in step 3) ---
    add_block(cs{1},[sys '/BusSource']);   add_block(cs{1},[sys '/BattSource']);
    add_block(s2ps,[sys '/S2PS_bus']);     add_block(s2ps,[sys '/S2PS_batt']);
    add_block('simulink/Signal Routing/Mux',[sys '/PBmux'],'Inputs','3');
    add_block('simulink/Discrete/Unit Delay',[sys '/PBdelay'],'SampleTime','Ts', ...
        'InitialCondition','[0; 243.7; 217.35]');
    add_block('simulink/User-Defined Functions/Fcn',[sys '/PowerBalance'], ...
        'Expr','u(1)*u(2)/u(3)*((u(1)>0)/0.95 + (u(1)<=0)*0.95)');
    set_param(conv,'Commented','on');  set_param(s2ps,'Commented','on');
    c=H(conv); vb=H(vBus); va=H(vBatt); m=H([sys '/PBmux']); d=H([sys '/PBdelay']);
    f=H([sys '/PowerBalance']); sb=H([sys '/S2PS_bus']); sa=H([sys '/S2PS_batt']);
    qb=H([sys '/BusSource']); qa=H([sys '/BattSource']);
    w(iref,sb.Inport(1));  w(sb.RConn(1),qb.RConn(1));
    w(iref,m.Inport(1));   w(vb.Outport(1),m.Inport(2));  w(va.Outport(1),m.Inport(3));
    w(m.Outport(1),d.Inport(1));  w(d.Outport(1),f.Inport(1));  w(f.Outport(1),sa.Inport(1));
    w(sa.RConn(1),qa.RConn(1));
    w(qb.RConn(2),c.RConn(2));  w(qb.LConn(1),c.RConn(1));
    w(qa.RConn(2),c.LConn(2));  w(qa.LConn(1),c.LConn(3));
    w(c.LConn(3),c.RConn(2));                       % common ground

    % --- the old 30% SOC stop would end runs early; lower it to 5% ---
    assert(numel(stp)==1,'Stop-limit block not found');  set_param(stp{1},'const','5')
    save_system(base,new);  close_system(new,0)
    fid=fopen('CHANGELOG.txt','a');
    fprintf(fid,['%s | GH_v2 | new SOC controller replaces lookup table; bidirectional ' ...
        'power-balance converter eta=0.95 (assumed); SOC stop 30%%->5%%\n'],char(datetime('now')));
    fclose(fid);
end

%% B. Run both cases
Cap_Ah = 7000;          % about 1.47 MWh at 210 V, sized from a 3-day energy balance
Rs     = 0.018;         % ohm, ASSUMED (about 5% drop at full current); needs a source
SOC0   = 0.55;
cases  = {'PVonly','PVBESS'};
res = struct();
for n = [2 1]                                   % battery case first: it sets Iset
    Iset_try = 190;  hist = zeros(0,2);
    for it = 1:5
        load_system(new)
        Battery.Qn = Cap_Ah;  Battery.Qinit = SOC0*Cap_Ah;  Battery.Q1 = 0.5*Cap_Ah;  Battery.Rs = Rs;
        Iset = Iset_try;  Imax = 700*(n==2);
        I_vect_heat = [0 0 0 0];   % heater OFF in both cases (ideal current source draws power with no supply)
        try
            out = sim(new,'ReturnWorkspaceOutputs','on','StopTime','3*24*3600');
        catch ME
            fprintf('%s FAILED: %s\n',cases{n},ME.message);
            for c = 1:numel(ME.cause), fprintf('  cause: %s\n',ME.cause{c}.message); end
            out = [];  close_system(new,0);  break
        end
        close_system(new,0)
        L = out.get('logsout_GreenHydrogenMicrogrid');
        q = squeeze(L.get('SOC').Values.Data);
        err = q(end) - q(1);
        fprintf('%s try %d: Iset %.1f A, SOC end-start %+.2f\n',cases{n},it,Iset,err);
        if n==1 || abs(err) < 0.25, break, end
        hist(end+1,:) = [Iset err];
        if size(hist,1) < 2
            Iset_try = Iset + 15*sign(err);
        else
            a = hist(end-1,:); b = hist(end,:);
            Iset_try = b(1) - b(2)*(b(1)-a(1))/(b(2)-a(2));
        end
    end
    if isempty(out), continue, end
    t  = L.get('SOC').Values.Time;
    g  = @(s) squeeze(L.get(s).Values.Data);
    T  = table(t, g('PSolar'), g('PElectrolyzer'), g('PStorage'), g('SOC'), g('mH2'), ...
        'VariableNames',{'time_s','PSolar_kW','PElec_kW','PStorage_kW','SOC_pct','H2_kg'});
    writetable(T, ['results_' cases{n} '.csv'])
    save(['run_step4_' cases{n} '.mat'],'out')
    dt = [diff(t); 0]/3600;
    r.Iset = Iset; r.H2 = T.H2_kg(end); r.PV = sum(T.PSolar_kW.*dt); r.EL = sum(T.PElec_kW.*dt);
    r.socA = T.SOC_pct(1); r.socB = T.SOC_pct(end); r.socMin = min(T.SOC_pct); r.socMax = max(T.SOC_pct);
    r.pmin = min(T.PElec_kW); r.pmax = max(T.PElec_kW); r.lowh = sum(dt(T.PElec_kW < 20));
    res.(cases{n}) = r;
end

%% C. Summary
for n = 1:2
    if ~isfield(res,cases{n}), continue, end
    r = res.(cases{n});
    fprintf(['\n%s (Iset %.1f A)\n  H2 %.2f kg | PV %.0f kWh | electrolyzer %.0f kWh\n' ...
        '  SOC start %.1f end %.1f min %.1f max %.1f\n' ...
        '  electrolyzer kW min %.1f max %.1f | hours below 20 kW: %.1f\n'], cases{n}, r.Iset, ...
        r.H2, r.PV, r.EL, r.socA, r.socB, r.socMin, r.socMax, r.pmin, r.pmax, r.lowh);
end
save('results_step4_summary.mat','res')
