function target=run_layers(name,models,steps)
% In a fresh MATLAB session in 02_MATLAB:
%   run_layers('repeat1',{'three','uniform','ten','continuous'},100000)
%   run_layers('myTest',{'myModel'},100000)
% Each model refers to 03_Models/<name>.csv, no CUDA recompilation.
arguments
    name (1,:) char
    models = ["three","uniform","ten","continuous"]
    steps (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(steps,500000)} = 100000
end
names=string(models);
assert(isvector(names) && ~isempty(names) && numel(unique(lower(names)))==numel(names));
names=names(:);
root=fileparts(fileparts(mfilename('fullpath')));
for s=[string(name);names]'
    assert(~isempty(regexp(char(s),'^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$','once')),'Unsafe or empty name');
end
target=fullfile(root,'05_Results',name);assert(~isfolder(target),'Please use a new experiment name.');
for s=names'
    read_profile(fullfile(root,'03_Models',s+".csv"));
end
script=fullfile(root,'04_Cases','run_suite.ps1');
cmd=sprintf('pwsh.exe -NoProfile -ExecutionPolicy Bypass -File "%s" -Name %s -Steps %d -Models "%s"',script,name,steps,char(strjoin(names,',')));
status=system(cmd,'-echo');
assert(status==0,'Check logs in %s',target);
if steps>=25000
    analyze_layers(name);
else
    for s=["vacuum";names]',read_scene(target,char(s));end
    fprintf('Short test only. Model and data checks passed, no transmission estimate.\n');
end
end
