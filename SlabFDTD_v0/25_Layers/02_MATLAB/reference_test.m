function Q=reference_test
% Replay only the old Case001 data to test analysis before the new run finishes.
root=fileparts(fileparts(mfilename('fullpath')));
old=fullfile(root,'00_Baseline');
oldmeta=struct('d2_wp',0,'d2_Ne0',0);
V=struct('key','vacuum','dt',.3125/(110e9*60*10),'dl',299792458/(110e9*60),'geom',oldmeta,'fields',1:41);
V.path=fullfile(root,'03_Models','three.csv');
P=V;P.key='three';P.model=read_profile(P.path);
V.sig=legacy_channels(old,'vacuum');P.sig=legacy_channels(old,'plasma');
V.status=jsondecode(fileread(fullfile(old,'vacuum_status.json')));
P.status=jsondecode(fileread(fullfile(old,'plasma_status.json')));
Q=compare_layers(V,P);
legend1=readtable(fullfile(old,'metrics.csv'));
r=Q.metrics;
format long g;disp([r.RMSE_dB(1:3),legend1.amplitude_RMSE_dB,r.RMSE_deg(1:3),legend1.phase_RMSE_deg]);format short;
assert(max(abs(r.RMSE_dB(1:3)-legend1.amplitude_RMSE_dB))<1e-8 && ...
       max(abs(r.RMSE_deg(1:3)-legend1.phase_RMSE_deg))<1e-8);
disp(r(:,1:5))
assert(abs(r.RMSE_dB(6)-.000215025)<1e-8);
fprintf('Case001 replay test passed. No new CUDA data used.\n');
end
function sig=legacy_channels(old,scene)
file=fullfile(old,[scene '_checkpoints.f64']);
fid=fopen(fullfile(old,[scene '_aligned_BA.f64']),'rb','ieee-le');assert(fid>=0);
proj=fread(fid,[2 inf],'double')';fclose(fid);
if isfile(file)
    fid=fopen(file,'rb','ieee-le');assert(fid>=0);bin=fread(fid,[40 inf],'double')';fclose(fid);
    sig=[-bin(:,5),bin(:,13),proj(:,1),-bin(:,6),bin(:,19),proj(:,2)];
    return
end
% Retain the original Case001 aligned samples, including the smallest subnormals.
origin=fullfile(fileparts(fileparts(old)),'26_Windows','02_MATLAB');
priorPath=path;restore=onCleanup(@()path(priorPath));
addpath(origin,'-end');
key='three';if strcmp(scene,'vacuum'),key='vacuum';end
S=v0_scene(key,100000);
sig=S.sig;sig(:,[3 6])=proj;
end
