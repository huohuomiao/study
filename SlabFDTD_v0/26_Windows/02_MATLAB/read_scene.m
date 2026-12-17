function S=read_scene(folder,key)
% Validate saved model, program, parameters, Yee map and raw probe data.
key=char(key);
assert(~isempty(regexp(key,'^[a-zA-Z0-9][a-zA-Z0-9_-]*$','once')));
cfg=jsondecode(fileread(fullfile(folder,'batch.json')));
assert(strcmp(cfg.version,'SLAB_V2'));
isVac=strcmp(key,'vacuum');
if isVac, inputName=cfg.vacuum_input;scene='vacuum';else, inputName=key;scene='plasma';end
assert(any(string(cfg.models)==string(inputName)));
D=fullfile(folder,key);
R=fullfile(D,'Rcs');s=jsondecode(fileread(fullfile(D,'status.json')));
assert(strcmp(s.name,key) && strcmp(s.scene,scene) && s.steps==cfg.steps && s.exit_code==0 && strcmp(s.state,'complete'),'Incomplete run');
src=fullfile(folder,'sources');
assert(strcmpi(cfg.sha256.SlabFDTD_exe,s.exe_sha256)&&strcmpi(digest(fullfile(src,'SlabFDTD.exe')),s.exe_sha256));
fn=[inputName '.csv'];path=fullfile(D,'model.csv');
assert(strcmpi(cfg.sha256.(matlab.lang.makeValidName(fn)),s.input_sha256) && ...
    strcmpi(digest(fullfile(src,fn)),s.input_sha256) && strcmpi(digest(path),s.input_sha256),'Input hash mismatch');
items={'checkpoints.f64','aligned_BA.f64','probe_data.txt','geometry.txt','d2_z.csv','slab_cells.csv','yee_z.csv'};
for j=1:numel(items)
    assert(strcmpi(digest(fullfile(R,items{j})),s.output_sha256.(matlab.lang.makeValidName(items{j}))),'Output hash mismatch: %s',items{j});
end
fid=fopen(fullfile(R,'geometry.txt'),'rt');a=textscan(fid,'%s%f');fclose(fid);
g=cell2struct(num2cell(a{2}),a{1},1);
assert(g.Z0==-79 && g.X0==395.5 && g.Y0==165.5 && g.ie_tot==333 && g.d2_nz==562 && g.d2_ny==460);
assert(g.k0==16 && g.kc==317 && g.profile_cells==150 && g.upml==5 && g.d2_source_k==480);
assert(abs(g.dt/(.3125/(110e9*60*10))-1)<1e-12 && abs(g.dl/(299792458/110e9/60)-1)<1e-12);
P=read_profile(path);ne=P.ne;nu=P.nu;
if isVac,ne(:)=0;end
A=readtable(fullfile(R,'d2_z.csv'),'VariableNamingRule','preserve');
B=readtable(fullfile(R,'slab_cells.csv'),'VariableNamingRule','preserve');
G=readtable(fullfile(R,'yee_z.csv'),'VariableNamingRule','preserve');
ix=min((1:151)',150);
assert(isequal(A.k2,(171:321)') && isequal(A.cell,ix) && isequal(A.segment,P.id(ix)) && ...
    isequal(A.Ez_active, double(~isVac & A.k2<321)));
assert(isequal(B.cell,(1:150)') && isequal(B.segment,P.id));
near(A.Ne_m3,ne(ix));near(B.Ne_m3,ne);near(A.nu_Hz,nu(ix));near(B.nu_Hz,nu);near(g.d2_Ne0,max(ne));
nu0=nu(ix)*2*pi;
near(A.decay,exp(-nu0*g.dt));
near(A.drive,ne(ix)*(1.602e-19)^2/9.109e-31.*exp(-nu0*g.dt/2)*g.dt);
assert(all(isfinite(B{:,:}),'all') && all(isfinite(A{:,:}),'all'));
if isVac
    assert(all(B{:,5:end}==0,'all') && all(A.drive==0) && g.d2_wp==0);
else
    near(B.Ex_C,exp(-2*pi*nu*g.dt));near(B.Ez_C,B.Ex_C);
    assert(all(B.Ex_A>0 & B.Ez_A>0),'Missing current coupling');
end
for part=["ex","ey","ez"]
    sel=strcmp(G.component,part);w=G(sel,:);k=w.k_1based;
    assert(isequal(k,(1:334-(part=="ez"))'));
    on=(k>=92-(part=="ez") & k<=242-(part=="ez") & ~isVac);
    assert(isequal(w.marker==4,on) && all(w.active_xy_points(on)==90300-300*(part=="ez")));
    assert(all(w.active_xy_points(~on)==0 & w.ne_m3(~on)==0 & w.nu_rads(~on)==0));
    if ~isVac
        z=min(150,max(1,k(on)-91));
        near(w.ne_m3(on),ne(z));near(w.nu_rads(on),2*pi*nu(z));
    end
end
pfile=fullfile(R,'probe_data.txt');
fid=fopen(pfile,'rt');lines=cell(5,1);
for j=1:5,lines{j}=fgetl(fid);end
fclose(fid);fields=strsplit(strtrim(lines{5}));
assert(contains(lines{4},'167 167 42 292') && numel(fields)==41 && ...
    isequal(fields([6 7 14 20]),{'d2_Ey_231_121','d2_Ey_231_371','d3_before_ex','d3_after_ex'}));
raw=readmatrix(pfile,'FileType','text','NumHeaderLines',5);
bin=read_bin(fullfile(R,'checkpoints.f64'),40);
proj=read_bin(fullfile(R,'aligned_BA.f64'),2);
assert(isequal(size(bin),[s.steps 40]) && isequal(size(proj),[s.steps 2]) && isequal(size(raw),[s.steps 41]));
assert(isequal(raw(:,1),(1:s.steps)') && all(isfinite(raw),'all') && all(isfinite(proj),'all'));
assert(max(abs(raw(:,2:end)-bin),[],'all')<1e-12,'Text vs raw check failed');
% Columns 1:3 B-point Ex (2-D historical sign rotated, 3-D and 2-D projected), 4:6 A.
% Text column 1 is the step. Binary records start with text column 2.
sig=[-bin(:,5),bin(:,13),proj(:,1),-bin(:,6),bin(:,19),proj(:,2)];
assert(max(abs(sig(:,[1 2 4 5])-raw(:,[6 14 7 20]).*[-1 1 -1 1]),[],'all')<1e-12,'Probe indexing mismatch');
S=struct('key',key,'status',s,'sig',sig,'dt',g.dt,'dl',g.dl,'geom',g,'model',P,'path',path,'fields',{fields}, ...
    'max_abs',max(abs(bin),[],1),'peak_steps',peak_indices(bin));
end
function i=peak_indices(x)
[~,i]=max(abs(x),[],1);
end
function a=read_bin(file,n)
fid=fopen(file,'rb','ieee-le');assert(fid>=0);a=fread(fid,[n inf],'double')';fclose(fid);
end
function near(a,b)
assert(isequal(size(a),size(b)) && all(abs(a-b)<=2e-11*abs(b)+1e-50,'all'),'Mismatch in material expansion or grid parameters');
end
function s=digest(file)
md=java.security.MessageDigest.getInstance('SHA-256');
fid=fopen(file,'rb');assert(fid>=0);
while true
    buff=fread(fid,2^20,'*int8');
    if isempty(buff),break;end
    md.update(buff);
end
fclose(fid);
s=reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]);
end
