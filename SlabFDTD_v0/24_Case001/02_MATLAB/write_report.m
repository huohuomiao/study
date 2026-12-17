function write_report(out,name,history,N,dt,peak,nuHz,T,M,D,bands)
template=fileread(fullfile(fileparts(mfilename('fullpath')),'report_template.html'),'Encoding','UTF-8');
pack=struct('name',name,'history',history,'N',N,'dt',dt,'peak',peak,'nuHz',nuHz,...
    'points',table2struct(T),'metrics',table2struct(M),'extra',table2struct(D),'bands',table2struct(bands));
html=strrep(template,'__CASE_DATA__',jsonencode(pack));
fid=fopen(fullfile(out,'report.html'),'wt','n','UTF-8');
assert(fid>=0);fprintf(fid,'%s',html);fclose(fid);
end
