function M = analyze_case001(name)
% Analyze an immutable CUDA pair. 'historical' uses only the two E03 inputs.
arguments
    name (1,:) char = 'Case001_100k'
end
assert(~isempty(regexp(name,'^[A-Za-z0-9_-]+$','once')));
root=fileparts(fileparts(mfilename('fullpath')));
reference=fullfile(root,'00_Original','MATLAB');
history=strcmpi(name,'historical');
% Text column numbers. The v0 archive stores only the four columns used here.
eyB=6;eyA=7;exB=14;exA=20;
if history
    folder=fullfile(root,'06_Validation','E03_replay');
    peak=3e19; nuHz=2e9; dt=.3125/(110e9*60*10);
    p=load_probe(fullfile(reference,'probe_data等离子体(1).txt'));
    v=load_probe(fullfile(reference,'probe_data 无等离子体.txt'));
else
    folder=fullfile(root,'05_Results',name);
    if strcmp(name,'Case001_100k') && ~isfile(fullfile(folder,'plasma','Rcs','probe_data.txt'))
        [p,status,sp]=archived_run(root,folder,'plasma','three');
        [v,statusV,sv]=archived_run(root,folder,'vacuum','vacuum');
        eyB=1;eyA=2;exB=3;exA=4;
    else
        [p,status,sp]=checked_run(folder,'plasma');
        [v,statusV,sv]=checked_run(folder,'vacuum');
    end
    assert(strcmp(status.exe_sha256,statusV.exe_sha256)&&strcmp(status.input_sha256,statusV.input_sha256)&&status.steps==statusV.steps,'Mismatched runs.');
    assert(isequal(sp,sv),'Inputs differ');
    assert(strcmpi(file_sha(fullfile(folder,'sources','TF23D.exe')),status.exe_sha256) && ...
        strcmpi(file_sha(fullfile(folder,'sources','case.in')),status.input_sha256),'Run snapshot mismatch');
    peak=sp(1); nuHz=sp(2);
    g=geometry(fullfile(folder,'plasma','Rcs','geometry.txt'));
    g0=geometry(fullfile(folder,'vacuum','Rcs','geometry.txt'));
    dt=g.dt;
    assert(dt==g0.dt && g.d2_Ne0==peak && g0.d2_Ne0==0 && g0.d2_wp==0);
    assert(g.d2_v==g0.d2_v && abs(g.d2_v/(2*pi*nuHz)-1)<1e-12);
    assert(g.Z0==-79 && g.X0==395.5 && g.Y0==165.5 && g0.Z0==g.Z0 && g0.X0==g.X0 && g0.Y0==g.Y0);
    check_grid(folder,peak,nuHz);
    model_case001(name);
end
out=fullfile(folder,'analysis'); if ~isfolder(out), mkdir(out); end
assert(isequal(size(p),size(v)) && size(p,1)>=25000);
N=size(p,1); t=(0:N-1)'*dt;
assert(max(abs([p(:,exB);v(:,exB)]))>0 && max(abs(p(:,exB)))>0,'No transmission signal');
% Same-point normalization. Column 14 is transmitted Ex, column 20 upstream total Ex.
% Ey at 6 and 7 is kept in the original sign for the ratio (sign cancels).
sig=[p(:,exB),v(:,exB),p(:,eyB),v(:,eyB),p(:,exA),v(:,exA),p(:,eyA),v(:,eyA)];
F=fft(sig-mean(sig,1));
freq=(0:N-1)'/(dt*N);
pos=freq>=50e6 & freq<=110e9;
f=freq(pos); F=F(pos,:); ghz=f/1e9;
T3=F(:,1)./F(:,2); T2=F(:,3)./F(:,4);
T0=theory_case001(f,peak,nuHz);
assert(all(isfinite([T3,T2,T0]),'all'));
ref3=dbnorm(F(:,2)); ref2=dbnorm(F(:,4)); inref=dbnorm(F(:,6));
valid=ref3>=-40;
assert(nnz(valid)>2,'Not enough native bins');
R3=(F(:,5)-F(:,6))./F(:,6); R2=(F(:,7)-F(:,8))./F(:,8);
% Tangential field ratios in identical half-spaces. Residual not an independent flux measurement.
Tpow=abs(T3).^2; Rpow=abs(R3).^2; residual=1-Tpow-Rpow;
amp=@(x)20*log10(max(realmin,abs(x)));
ang=@(x)angle(x)*180/pi;
a3=amp(T3);a2=amp(T2);a0=amp(T0);
da=[a2-a0,a3-a0,a3-a2];
dp=[ang(T2./T0),ang(T3./T0),ang(T3./T2)];
tags=["2D vs TM";"3D vs TM";"3D vs 2D"];
M=table(tags, repmat(sum(valid),3,1),sqrt(mean(da(valid,:).^2))', ...
    sqrt(mean(dp(valid,:).^2))',max(abs(da(valid,:)))',max(abs(dp(valid,:)))',...
    'VariableNames',{'pair','bins','amplitude_RMSE_dB','phase_RMSE_deg','max_abs_dB','max_abs_deg'});
disp(M); writetable(M,fullfile(out,'metrics.csv'));
T=table(ghz,ref3,ref2,valid,a0,a2,a3,ang(T0),ang(T2),ang(T3),da(:,1),da(:,2),da(:,3),...
    dp(:,1),dp(:,2),dp(:,3),real(T0),imag(T0),real(T2),imag(T2),real(T3),imag(T3),...
    'VariableNames',{'GHz','vacuum_3D_dB','vacuum_2D_dB','valid_E03','theory_TM_dB','D2_dB','D3_dB',...
    'theory_phase_deg','D2_phase_deg','D3_phase_deg','D2_minus_TM_dB','D3_minus_TM_dB','D3_minus_D2_dB',...
    'D2_minus_TM_deg','D3_minus_TM_deg','D3_minus_D2_deg','theory_re','theory_im','D2_re','D2_im','D3_re','D3_im'});
writetable(T,fullfile(out,'transmission.csv'));
powerTable=table(ghz,inref,valid & inref>=-40,abs(R3),ang(R3),Tpow,Rpow,residual,abs(T2).^2,abs(R2).^2,1-abs(T2).^2-abs(R2).^2,...
    'VariableNames',{'GHz','vacuum_incident_dB','valid_reference','abs_R_probe','phase_R_probe_deg','power_T_3D',...
    'power_R_3D','residual_3D','power_T_2D','power_R_2D','residual_2D'});
writetable(powerTable,fullfile(out,'reflection_diagnostic.csv'));
% Direct evaluation at requested frequencies. Keep DC, no zero padding, no claim
% of extra independent bins. Last two columns test sensitivity to window duration.
fq=unique([.05 .1 .2 .5 1:110 ghz(:)'])'; fq=fq(fq>=.05 & fq<=110);
cuts=unique(floor(N*[.25 .5 .75 1]));
Z=complex(zeros(numel(fq),4,numel(cuts)));
for l=1:numel(cuts)
    for j=1:16:numel(fq)
        ix=j:min(j+15,numel(fq)); it=1:cuts(l);
        Z(ix,:,l)=exp((-2i*pi*1e9*fq(ix))*t(it).')*sig(it,1:4);
    end
end
d3=squeeze(Z(:,1,:)./Z(:,2,:)); d2=squeeze(Z(:,3,:)./Z(:,4,:));
tm=theory_case001(1e9*fq,peak,nuHz);
D=table(fq,amp(tm),dbnorm(Z(:,2,end)),amp(d3(:,1)),amp(d3(:,2)),amp(d3(:,3)),amp(d3(:,4)),...
    amp(d2(:,4)),ang(d3(:,4)),ang(tm),amp(d3(:,4))-amp(tm),ang(d3(:,4)./tm),...
    amp(d3(:,4))-amp(d3(:,3)),ang(d3(:,4)./d3(:,3)),...
    'VariableNames',{'GHz','TM_dB','vacuum_ref_dB','D3_quarter_dB','D3_half_dB','D3_75pct_dB','D3_full_dB',...
    'D2_full_dB','D3_phase_deg','TM_phase_deg','D3_minus_TM_dB','D3_minus_TM_deg','full_minus_75pct_dB','full_minus_75pct_deg'});
writetable(D,fullfile(out,'frequency_diagnostic.csv'));
[hit,loc]=ismember(ghz,fq);assert(all(hit));
assert(max(abs(T3-d3(loc,end)))<1e-8 && max(abs(T2-d2(loc,end)))<1e-8,'DFT consistency failed');
% Native data only. Keep the window test on exactly the same frequencies.
edges=[.05 10 30 60 90 110]; bb=zeros(numel(edges)-1,13);
for b=1:numel(edges)-1
    m=valid & ghz>=edges(b) & (ghz<edges(b+1) | (b==numel(edges)-1 & ghz<=edges(b+1)));
    if ~any(m),continue;end
    x=ghz(m); y=da(m,2); z=dp(m,2); [~,ia]=max(abs(y)); [~,ip]=max(abs(z));
    bb(b,:)=[edges(b),edges(b+1),numel(x),min(x),max(x),sqrt(mean(y.^2)),sqrt(mean(z.^2)),...
        x(ia),y(ia),x(ip),z(ip),max(abs(D.full_minus_75pct_dB(loc(m)))),max(abs(D.full_minus_75pct_deg(loc(m))))];
end
bands=array2table(bb(bb(:,3)>0,:),'VariableNames',{'band_lo_GHz','band_hi_GHz','bins','first_GHz','last_GHz',...
    'D3_TM_RMSE_dB','D3_TM_RMSE_deg','worst_amp_GHz','signed_amp_dB','worst_phase_GHz','signed_phase_deg',...
    'max_window_abs_dB','max_window_abs_deg'});
assert(sum(bands.bins)==nnz(valid));
writetable(bands,fullfile(out,'frequency_bands.csv'));
if N==100000 && peak==3e19 && nuHz==2e9
    old=readtable(fullfile(reference,'三维0度极化_透射系数结果.csv'));
    assert(max(abs(old.frequency_ghz-ghz))<1e-8);
    diff_all=[a3-old.sim_ex_db,a2-old.d2_ey_db,a0-old.theory_tm_db,...
        wrap(ang(T3)-old.sim_phase_wrapped_deg),wrap(ang(T2)-old.d2_phase_wrapped_deg),wrap(ang(T0)-old.theory_phase_wrapped_deg)];
    W=array2table([ghz,diff_all],'VariableNames',{'GHz','D3_diff_dB','D2_diff_dB','TM_diff_dB','D3_diff_deg','D2_diff_deg','TM_diff_deg'});
    writetable(W,fullfile(out,'compared_to_E03.csv'));
    fprintf('Max absolute change from historical E03 at native bins [dB 3D 2D TM, deg 3D 2D TM]\n');
    disp(max(abs(diff_all)));
    if history,assert(max(abs(diff_all),[],'all')<1e-7);end
end
writetable(table(t*1e12,p(:,exA),v(:,exA),p(:,exA)-v(:,exA),p(:,exB),v(:,exB),-p(:,eyA),-v(:,eyA),-p(:,eyB),-v(:,eyB),...
    'VariableNames',{'time_ps','A_total','A_vac','A_difference','B_plasma','B_vac','D2_A_total','D2_A_vac','D2_B_plasma','D2_B_vac'}),fullfile(out,'waveforms.csv'));
save(fullfile(out,'spectrum.mat'),'T0','T2','T3','R2','R3','f','valid','dt','N','peak','nuHz','da','dp','M','D','cuts','fq','d3','d2','tm','T','powerTable','bands');
report=struct('name',name,'history',history,'N',N,'dt_s',dt,'duration_s',N*dt,'resolution_Hz',1/(N*dt),...
    'valid_count',nnz(valid),'valid_min_Hz',min(f(valid)),'valid_max_Hz',max(f(valid)),...
    'peak_Ne_m3',peak,'nu_Hz',nuHz,'metrics',table2struct(M),'df_check_abs',max(abs(T3-d3(loc,end))),...
    'B_tail_over_peak',max(abs(sig(floor(.9*N)+1:end,1)))/max(abs(sig(:,1))),...
    'B_vac_tail_over_peak',max(abs(sig(floor(.9*N)+1:end,2)))/max(abs(sig(:,2))));
fid=fopen(fullfile(out,'summary.json'),'wt','n','UTF-8');assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(report,'PrettyPrint',true));fclose(fid);
fprintf('%s N=%d dt=%.16g df=%.6f GHz valid=%d/%d\n',name,N,dt,1e-9/(N*dt),nnz(valid),numel(f));
write_report(out,name,history,N,dt,peak,nuHz,T,M,D,bands);
plot_case001(out,name,t,sig,ghz,valid,T0,T2,T3,da,dp,ref3,ref2,D);
end

function A=load_probe(file)
fid=fopen(file,'r'); assert(fid>=0); raw=cell(1,5);
for j=1:5, raw{j}=fgetl(fid); end
fclose(fid);
fields=strsplit(strtrim(raw{5}));
assert(contains(raw{4},'167 167 42 292') && isequal(fields([6 7 14 20]),{'d2_Ey_231_121','d2_Ey_231_371','d3_before_ex','d3_after_ex'}),'Probe location/header mismatch.');
A=readmatrix(file,'FileType','text','NumHeaderLines',5);
assert(size(A,2)==41 && all(isfinite(A),'all') && isequal(A(:,1),(1:size(A,1))'),'Bad probe trace');
end
function [A,status,inputPair]=checked_run(folder,scene)
path=fullfile(folder,scene);
status=jsondecode(fileread(fullfile(path,'status.json')));
assert(strcmp(status.scene,scene)&&strcmp(status.state,'complete')&&status.exit_code==0,'Incomplete CUDA case');
str=strsplit(strtrim(fileread(fullfile(path,'case.in'))));assert(strcmp(str{1},'CASE001_V1'));
inputPair=str2double(str(2:3));
file=fullfile(path,'Rcs','probe_data.txt');
assert(strcmpi(file_sha(file),status.probe_sha256)&&strcmpi(file_sha(fullfile(path,'case.in')),status.input_sha256),'Trace or input modified');
A=load_probe(file);
assert(size(A,1)==status.steps);
fid=fopen(fullfile(path,'Rcs','checkpoints.f64'),'rb','ieee-le');assert(fid>=0);
b=fread(fid,[40 inf],'double')';fclose(fid);
assert(isequal(size(b),[size(A,1),40])&&max(abs(A(:,2:41)-b),[],'all')<1e-12,'Raw probe mismatch');
end
function s=file_sha(file)
md=java.security.MessageDigest.getInstance('SHA-256');
fid=fopen(file,'rb');assert(fid>=0);
while true
    piece=fread(fid,2^20,'*int8');
    if isempty(piece),break;end
    md.update(piece);
end
fclose(fid);s=reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]);
end
function g=geometry(file)
fid=fopen(file);assert(fid>=0);a=textscan(fid,'%s%f');fclose(fid);
g=cell2struct(num2cell(a{2}),a{1},1);
end
function check_grid(folder,peak,nuHz)
G=readtable(fullfile(folder,'plasma','Rcs','yee_z.csv'));
V=readtable(fullfile(folder,'vacuum','Rcs','yee_z.csv'));
assert(~any(V.marker==4|V.ne_m3~=0|V.active_xy_points~=0));
for c=["ex","ey","ez"]
    s=G(strcmp(G.component,c)&G.marker==4,:);
    k=s.k_1based;
    assert(isequal(k,(92-(c=="ez"):242-(c=="ez"))'));
    expected=peak*ones(size(k));expected(k>=142)=peak*.1;expected(k>=192)=peak*.01;
    assert(max(abs(s.ne_m3./expected-1))<1e-12 && max(abs(s.nu_rads/(2*pi*nuHz)-1))<1e-12);
end
end
function out=dbnorm(F)
out=20*log10(max(realmin,abs(F)/max(abs(F))));
end
function a=wrap(x)
a=mod(x+180,360)-180;
end

function [A,status,inputPair]=archived_run(root,folder,scene,key)
% The 40-channel Case001 and Z01 files have identical SHA-256, checked at packaging.
origin=fullfile(fileparts(root),'26_Windows','02_MATLAB');
priorPath=path;restore=onCleanup(@()path(priorPath));
addpath(origin,'-end');
S=v0_scene(key,100000);
status=jsondecode(fileread(fullfile(folder,scene,'status.json')));
assert(strcmp(status.scene,scene) && strcmp(status.state,'complete') && status.exit_code==0 && status.steps==100000);
input=fullfile(folder,scene,'case.in');assert(strcmpi(file_sha(input),status.input_sha256));
str=strsplit(strtrim(fileread(input)));assert(strcmp(str{1},'CASE001_V1'));
inputPair=str2double(str(2:3));assert(isequal(inputPair,[3e19 2e9]));
links=jsondecode(fileread(fullfile(fileparts(root),'audit','record_checks.json')));
assert(strcmpi(links.(scene).Case001_40_sha256,S.status.output_sha256.checkpoints_f64));
A=[-S.sig(:,1),-S.sig(:,4),S.sig(:,2),S.sig(:,5)];
end
