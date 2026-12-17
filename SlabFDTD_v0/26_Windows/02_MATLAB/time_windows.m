function R=time_windows(name,wanted)
% Full run: time_windows('Z02_400k'). A named subset only updates its subfolders.
% time_windows('replay') is a separate 25/50/100k regression on archived data.
arguments
    name (1,:) char = 'Z02_400k'
    wanted = []
end
assert(~isempty(regexp(name,'^[a-zA-Z0-9_-]+$','once')));
home=fileparts(fileparts(mfilename('fullpath')));
old=fullfile(home,'00_Reference','Z01_100k');
prior=jsondecode(fileread(fullfile(old,'batch.json')));
replay=strcmp(name,'replay');
if replay
    folder=old;dest=fullfile(home,'06_Validation','replay');
    N=[25000 50000 100000];
    fprintf('OFFLINE SOFTWARE TEST ONLY. Archived records, not 400k results.\n');
else
    folder=fullfile(home,'05_Results',name);dest=fullfile(folder,'analysis');
    cfg=jsondecode(fileread(fullfile(folder,'batch.json')));
    N=[100000 200000 400000];
    assert(strcmp(cfg.name,name) && cfg.steps==N(end) && isequal(cfg.sha256,prior.sha256) && ...
        strcmp(cfg.vacuum_input,prior.vacuum_input) && isequal(cfg.models,prior.models),'New batch differs from reference configuration');
end
if ~isfolder(dest),mkdir(dest);end
allkeys=["uniform","three","ten","continuous"];
if isempty(wanted)
    keys=allkeys;
else
    keys=reshape(string(wanted),1,[]);
    assert(all(ismember(keys,allkeys)) && numel(unique(keys))==numel(keys));
end
V=scene(folder,old,'vacuum',replay);
out=cell(numel(keys),1);
for j=1:numel(keys)
    k=char(keys(j));
    fprintf('Analyzing %s at %d / %d / %d steps\n',k,N);
    S=scene(folder,old,k,replay);
    A=time_case(V,S,N,fullfile(old,'analysis',k));
    assert(isequal(A.diagnostics.all_bins,round(floor(110e9*N(:)*S.dt))));
    sub=fullfile(dest,k);
    if ~isfolder(sub),mkdir(sub);end
    files=["native","native_metrics","direct","theory","theory50","common","dense","metrics","changes","trends","diagnostics","legacy","endpoints","focus"];
    for field=files
        writetable(A.(field),fullfile(sub,field+".csv"));
    end
    save(fullfile(sub,'time_case.mat'),'A');
    out{j}=A;
    ix=A.metrics.grid=="common" & A.metrics.band=="all";
    disp(A.metrics(ix,{'model','comparison','steps','bins','RMSE_dB','RMSE_deg'}));
end
R=struct('name',name,'N',N,'keys',keys,'cases',{out});
if isequal(keys,allkeys)
    for field=["metrics","changes","trends","diagnostics","legacy","endpoints","focus","common"]
        parts=cellfun(@(a)a.(field),out,'UniformOutput',false);
        t=vertcat(parts{:});
        R.(field)=t;
        writetable(t,fullfile(dest,field+".csv"));
    end
    q=R.metrics;
    R.summary=q(q.grid=="common" & q.band=="all",:);
    R.native=q(q.grid=="native" & q.band=="all",:);
    R.dense=q(q.grid=="dense" & q.band=="all",:);
    assert(all(R.summary.bins==floor(N(1)*V.dt*110e9)) && all(R.dense.bins==2200));
    writetable(R.summary,fullfile(dest,'summary.csv'));
    writetable(R.native,fullfile(dest,'native_summary.csv'));
    writetable(R.dense,fullfile(dest,'dense_summary.csv'));
    writetable(R.metrics(R.metrics.grid=="common" & R.metrics.band~="all",:),fullfile(dest,'bands.csv'));
    save(fullfile(dest,'all_windows.mat'),'R');
    if ~replay
        check_old(R,old);
        time_figures(R,dest);
    end
end
fprintf('PASS %s  %s\n',name,dest);
end

function S=scene(folder,old,k,replay)
% v0 contains the exact six signals used by time_case, not the other channels.
if replay
    S=v0_scene(k,100000);
    return
end
if isfile(fullfile(folder,'signals_v0.json')) && ~isfile(fullfile(folder,k,'Rcs','checkpoints.f64'))
    [~,batch]=fileparts(folder);assert(strcmp(batch,'Z02_400k'));
    S=v0_scene(k,400000);
    return
end
% A new, uncompressed run must still pass all original read_scene checks.
S=read_scene(folder,k);
ref=fullfile(old,k);
orig=jsondecode(fileread(fullfile(ref,'status.json')));
assert(strcmp(orig.exe_sha256,S.status.exe_sha256) && strcmp(orig.input_sha256,S.status.input_sha256));
for file=["geometry.txt","d2_z.csv","slab_cells.csv","yee_z.csv"]
    h=orig.output_sha256.(matlab.lang.makeValidName(file));
    v0_digest(fullfile(ref,'Rcs',file),h);
    v0_digest(fullfile(folder,k,'Rcs',file),h);
end
% The Z01 status file records the digest of each original 100k-step file.
v0_digest(fullfile(folder,k,'Rcs','checkpoints.f64'),orig.output_sha256.checkpoints_f64,100000*40*8);
v0_digest(fullfile(folder,k,'Rcs','aligned_BA.f64'),orig.output_sha256.aligned_BA_f64,100000*2*8);
fprintf('%s: all 42 channels through 100000 steps match the Z01 SHA-256 values.\n',k);
end

function check_old(R,old)
z=readtable(fullfile(old,'analysis','comparison.csv'));
for k=R.keys
    y=R.summary(R.summary.model==k & R.summary.steps==100000,:);
    w=z(string(z.model)==k,:);
    assert(isequal(y.comparison,["D2-TM";"D3-TM";"D3-D2"]));
    ref=[w.D2_RMSE_dB w.D2_RMSE_deg; w.D3_RMSE_dB w.D3_RMSE_deg;w.D3_vs_D2_RMSE_dB w.D3_vs_D2_RMSE_deg];
    assert(max(abs(ref-y{:,{'RMSE_dB','RMSE_deg'}}),[],'all')<1e-8,'100k summary changed');
end
end
