function M=analyze_layers(name)
% Analyze the full experiment. Load only the snapshots under 05_Results.
arguments
    name (1,:) char = 'Z01_100k'
end
assert(~isempty(regexp(name,'^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$','once')));
root=fileparts(fileparts(mfilename('fullpath')));folder=fullfile(root,'05_Results',name);
cfg=jsondecode(fileread(fullfile(folder,'batch.json')));assert(cfg.steps>=25000 && strcmp(cfg.name,name));
keys=string(cfg.models);keys=keys(:);
order=["uniform"; "three"; "ten"; "continuous"];
if isequal(sort(keys),sort(order)), keys=order;end
V=layer_input(root,folder,'vacuum');
out=fullfile(folder,'analysis');if ~isfolder(out),mkdir(out);end
C=cell(numel(keys),1);metrics=C;quality=C;bands=C;rows=C;
baseline=fullfile(root,'00_Baseline','transmission.csv');
for j=1:numel(keys)
    key=char(keys(j));S=layer_input(root,folder,key);
    Q=compare_layers(V,S);C{j}=Q;
    disp(Q.metrics(1:3,1:5));
    d=fullfile(out,key);if ~isfolder(d),mkdir(d);end
    writetable(Q.spectrum,fullfile(d,'transmission.csv'));
    writetable(Q.extra,fullfile(d,'frequency_diagnostic.csv'));
    writetable(Q.checks,fullfile(d,'theory_convergence.csv'));
    writetable(Q.metrics,fullfile(d,'metrics.csv'));
    m=Q.metrics;
    h=Q.diagnostics;
    metrics{j}=m;quality{j}=h;bands{j}=Q.bands;
    rows{j}=table(string(key),m.bins(1),m.RMSE_dB(1),m.RMSE_dB(2),m.RMSE_deg(1),m.RMSE_deg(2),m.RMSE_dB(3),m.RMSE_deg(3),...
        m.worst_amp_GHz(2),m.signed_worst_dB(2),m.worst_phase_GHz(2),m.signed_worst_deg(2), ...
        Q.extra.D2_minus_TM_dB(1),Q.extra.D3_minus_TM_dB(1),Q.extra.D3_window_dB(1),...
        'VariableNames',{'model','bins','D2_RMSE_dB','D3_RMSE_dB','D2_RMSE_deg','D3_RMSE_deg','D3_vs_D2_RMSE_dB','D3_vs_D2_RMSE_deg',...
        'D3_max_amp_GHz','D3_signed_max_dB','D3_max_phase_GHz','D3_signed_max_deg','D2_error_50MHz_dB','D3_error_50MHz_dB','D3_window_50MHz_dB'});
    % Reflection referenced to A. An E-field fraction is not a flux integration.
    RF=table(Q.f/1e9,abs(Q.R(:,1)),abs(Q.R(:,2)),angle(Q.R(:,1))*180/pi,angle(Q.R(:,2))*180/pi, ...
        abs(Q.T(:,1)).^2,abs(Q.T(:,2)).^2,1-abs(Q.T(:,1)).^2-abs(Q.R(:,1)).^2,1-abs(Q.T(:,2)).^2-abs(Q.R(:,2)).^2,...
        'VariableNames',{'GHz','abs_R2','abs_R3','phase_R2_deg','phase_R3_deg','power_T2','power_T3','residual_2','residual_3'});
    writetable(RF,fullfile(d,'reflection_diagnostic.csv'));
    % Store time traces in full precision without changing the raw folder.
    t=(0:Q.N-1)'*Q.dt;plasma=S.sig;vacuum=V.sig;
    channels=["B_D2_231","B_D3","B_D2_229p5","A_D2_231","A_D3","A_D2_229p5"];
    save(fullfile(d,'result.mat'),'Q','t','plasma','vacuum','channels');
    if strcmp(key,'three') && Q.N==100000 && isfile(baseline) && isequal(S.model.rows,[50 3e19 3e19 1 2e9;50 3e18 3e18 1 2e9;50 3e17 3e17 1 2e9])
        old=readtable(baseline);W=Q.spectrum;
        assert(max(abs(W.GHz-old.GHz))<1e-8);
        vd=table(W.GHz,W.D2_dB-old.D2_dB,W.D3_dB-old.D3_dB,W.TM_dB-old.theory_TM_dB,...
            wrap180(W.D2_deg-old.D2_phase_deg),wrap180(W.D3_deg-old.D3_phase_deg),wrap180(W.TM_deg-old.theory_phase_deg),...
            'VariableNames',{'GHz','delta_2D_dB','delta_3D_dB','delta_TM_dB','delta_2D_deg','delta_3D_deg','delta_TM_deg'});
        writetable(vd,fullfile(d,'versus_case001.csv'));
        fprintf('Three vs Case001, max abs delta (2D 3D theory, dB then deg): ');disp(max(abs(vd{:,2:end})));
    end
end
M=vertcat(rows{:});H=vertcat(quality{:});A=vertcat(metrics{:});G=vertcat(bands{:});
writetable(M,fullfile(out,'comparison.csv'));writetable(H,fullfile(out,'diagnostics.csv'));
writetable(A,fullfile(out,'all_metrics.csv'));writetable(G,fullfile(out,'bands.csv'));
detail_layers(out,C);
[B,J]=supplement_layers(C,out);
save(fullfile(out,'all_results.mat'),'C','M','H','A','G','keys','B','J');
plot_layers(out,C);
make_report(out,name,C,M,B,J);
disp(M(:,1:8));
fprintf('Ready: %s\n',fullfile(out,'report.html'));
end
function a=wrap180(x)
a=mod(x+180,360)-180;
end

function S=layer_input(root,folder,key)
[~,batch]=fileparts(folder);
if ~strcmp(batch,'Z01_100k') || isfile(fullfile(folder,key,'Rcs','checkpoints.f64'))
    S=read_scene(folder,key);
    return
end
% The original Z01 waveforms equal the first 100000 steps of Z02 bit for bit.
origin=fullfile(fileparts(root),'26_Windows','02_MATLAB');
priorPath=path;restore=onCleanup(@()path(priorPath));
addpath(origin,'-end');
S=v0_scene(key,100000);
s=jsondecode(fileread(fullfile(folder,key,'status.json')));
assert(isequal(s,S.status),'Z01 and the archived reference status must agree');
S.path=fullfile(folder,key,'model.csv');
v0_digest(S.path,s.input_sha256);
v0_digest(fullfile(folder,'sources','SlabFDTD.exe'),s.exe_sha256);
S.model=read_profile(S.path);
end
