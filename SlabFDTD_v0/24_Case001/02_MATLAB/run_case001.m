function result = run_case001(name,steps,peak,nuHz)
% Example: run_case001('new01',100000,3e19,2e9)
% INCIDENCE, GRID AND LAYER RATIOS FIXED. A new name is required each time.
arguments
    name (1,:) char = ['pair_' char(datetime('now','Format','yyyyMMdd_HHmmss'))]
    steps (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(steps,500000)} = 100000
    peak (1,1) double {mustBePositive,mustBeFinite,mustBeLessThanOrEqual(peak,1e22)} = 3e19
    nuHz (1,1) double {mustBeFinite,mustBeInRange(nuHz,1e6,1e13)} = 2e9
end
assert(~isempty(regexp(name,'^[A-Za-z0-9_-]+$','once')) && ~strcmpi(name,'historical'),'Use only letters, digits, dash and underscore.');
root=fileparts(fileparts(mfilename('fullpath')));
assert(~isfolder(fullfile(root,'05_Results',name)),'Name exists; please preserve previous data.');
cfg=[name '_settings.in'];
file=fullfile(root,'04_Cases',cfg);
assert(~isfile(file),'Run configuration exists');
fid=fopen(file,'wt'); assert(fid>=0);
fprintf(fid,'CASE001_V1 %.17g %.17g\n',peak,nuHz);
fclose(fid);
[hasPwsh,~]=system('where pwsh.exe');
if hasPwsh==0, shell='pwsh.exe'; else, shell='powershell.exe'; end
script=fullfile(root,'04_Cases','run_pair.ps1');
cmd=sprintf('%s -NoProfile -ExecutionPolicy Bypass -File "%s" -Name %s -Steps %d -Config %s',shell,script,name,steps,cfg);
code=system(cmd,'-echo');
assert(code==0,'CUDA pair failed, see 05_Results/%s',name);
result=fullfile(root,'05_Results',name);
if steps>=25000
    analyze_case001(name);
else
    fprintf('Short test only. No transmission metric for %d steps.\n',steps);
end
end
