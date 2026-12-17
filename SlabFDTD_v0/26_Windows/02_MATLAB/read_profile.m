function P=read_profile(file,refine)
% Read the single solver input, with optional subcells for theory only.
if nargin<2,refine=1;end
validateattributes(refine,{'double'},{'integer','positive','scalar','finite'});
fid=fopen(file,'rt','n','UTF-8');assert(fid>=0,'Cannot open %s',file);
hdr=fgetl(fid);fclose(fid);hdr=strrep(hdr,char(65279),'');
assert(strcmp(hdr,'cells,Ne_low_m3,Ne_high_m3,power,nu_Hz'),'Wrong model.csv header');
rows=readmatrix(file,'FileType','text','Delimiter',',','NumHeaderLines',1);
assert(size(rows,2)==5 && all(isfinite(rows),'all') && size(rows,1)>=1,'Bad table');
assert(all(rows(:,1)==floor(rows(:,1)) & rows(:,1)>0) && sum(rows(:,1))==150,'Need 150 cells');
assert(all(rows(:,2:3)>0 & rows(:,2:3)<=1e22,'all') && all(rows(:,4)>0 & rows(:,4)<=100));
assert(all(rows(:,5)>=1e6 & rows(:,5)<=1e13));
P=struct;P.rows=rows;P.hasRamp=any(rows(:,2)~=rows(:,3));
P.ne=zeros(150*refine,1);P.nu=P.ne;P.id=P.ne;
k=0;
for j=1:size(rows,1)
    width=rows(j,1)*refine; ix=k+(1:width);
    a=(width:-1:0)'/width;p=rows(j,4);
    avg=-width*diff(a.^(p+1))/(p+1);
    P.ne(ix)=rows(j,3)+(rows(j,2)-rows(j,3))*avg;
    P.nu(ix)=rows(j,5);P.id(ix)=j;
    k=k+width;
end
P.meanNe=sum(rows(:,1).*(rows(:,3)+(rows(:,2)-rows(:,3))./(1+rows(:,4))))/150;
assert(all(P.ne>0) && abs(mean(P.ne)/P.meanNe-1)<5e-13);
P.d=0.006813465/numel(P.ne);
end
