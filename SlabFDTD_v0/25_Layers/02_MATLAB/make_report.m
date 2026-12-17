function make_report(out,name,C,M,B,J)
% Offline, single-page report. PNG and CSV links stay relative.
d=struct;
d.name=name;d.N=C{1}.N;d.dt=C{1}.dt;
if isempty(J),d.coarse=[];else,d.coarse=table2struct(J);end
d.models=cell(numel(C),1);
for i=1:numel(C)
    q=C{i};
    d.models{i}=struct('name',q.name,'profile',q.model.ne,'segments',size(q.model.rows,1),'mean',q.model.meanNe, ...
        'ramp',q.model.hasRamp,'rate',[min(q.model.nu),max(q.model.nu)],'header',table2struct(M(i,:)),'bandsensitivity',table2struct(B(i,:)),...
        'p',table2struct(q.spectrum),'metrics',table2struct(q.metrics),'health',table2struct(q.diagnostics), ...
        'bands',table2struct(q.bands),'diag',table2struct(q.extra(ismember(q.extra.GHz,[.05,.1,.2,.5,1,110]),:)));
end
template=fileread(fullfile(fileparts(mfilename('fullpath')),'layer_report.html'),'Encoding','UTF-8');
page=strrep(template,'__DATA__',jsonencode(d));
fid=fopen(fullfile(out,'report.html'),'wt','n','UTF-8');assert(fid>=0);
fprintf(fid,'%s',page);assert(fclose(fid)==0);
end
