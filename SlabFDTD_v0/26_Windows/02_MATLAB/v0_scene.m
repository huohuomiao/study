function S=v0_scene(key,steps)
% Read the archived analysis signals only. New CUDA runs still use read_scene.
arguments
    key (1,:) char {mustBeMember(key,{'vacuum','uniform','three','ten','continuous'})}
    steps (1,1) double {mustBeMember(steps,[100000 400000])} = 400000
end
home=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(home,'05_Results','Z02_400k');
old=fullfile(home,'00_Reference','Z01_100k',key);
meta=jsondecode(fileread(fullfile(folder,'signals_v0.json')));
assert(strcmp(meta.format,'SLAB_V0_U64D6_LE') && meta.steps==400000);
cols={'B_D2_231';'B_D3';'B_D2_229p5';'A_D2_231';'A_D3';'A_D2_229p5'};
assert(isequal(meta.channels(:),cols),'Unexpected v0 probe order');
rec=meta.records.(key);
D=fullfile(folder,key);R=fullfile(D,'Rcs');
cfg=jsondecode(fileread(fullfile(folder,'batch.json')));
s=jsondecode(fileread(fullfile(D,'status.json')));
prior=jsondecode(fileread(fullfile(old,'status.json')));
assert(strcmp(s.name,key) && strcmp(s.state,'complete') && s.steps==400000 && s.exit_code==0);
assert(strcmp(prior.name,key) && prior.steps==100000 && strcmp(prior.state,'complete') && prior.exit_code==0);
assert(strcmp(s.exe_sha256,prior.exe_sha256) && strcmp(s.input_sha256,prior.input_sha256));
assert(isequal(rec.inputs.checkpoints_f64,s.output_sha256.checkpoints_f64) && ...
       isequal(rec.inputs.aligned_BA_f64,s.output_sha256.aligned_BA_f64));
model=key;
if strcmp(key,'vacuum'),model=cfg.vacuum_input;end
inp=[model '.csv'];path=fullfile(D,'model.csv');
assert(strcmp(s.exe_sha256,cfg.sha256.SlabFDTD_exe) && strcmp(s.input_sha256,cfg.sha256.(matlab.lang.makeValidName(inp))));
v0_digest(fullfile(folder,'sources','SlabFDTD.exe'),s.exe_sha256);
v0_digest(fullfile(folder,'sources',inp),s.input_sha256);
v0_digest(path,s.input_sha256);
v0_digest(fullfile(old,'model.csv'),prior.input_sha256);
for name=["geometry.txt","d2_z.csv","slab_cells.csv","yee_z.csv"]
    tag=matlab.lang.makeValidName(name);
    assert(strcmp(s.output_sha256.(tag),prior.output_sha256.(tag)));
    v0_digest(fullfile(R,name),s.output_sha256.(tag));
    v0_digest(fullfile(old,'Rcs',name),prior.output_sha256.(tag));
end
file=fullfile(R,'signals_v0.bin');
v0_digest(file,rec.packed_sha256);
sig=unpack_signals(file,meta.steps,rec);
fid=fopen(fullfile(R,'geometry.txt'),'rt');assert(fid>=0);
a=textscan(fid,'%s%f');fclose(fid);
g=cell2struct(num2cell(a{2}),a{1},1);
assert(abs(g.dt/(.3125/(110e9*60*10))-1)<1e-12 && g.profile_cells==150);
if steps==100000
    s=prior;
    path=fullfile(old,'model.csv');
end
S=struct('key',key,'status',s,'sig',sig(1:steps,:),'dt',g.dt,'dl',g.dl,'geom',g, ...
    'model',read_profile(path),'path',path,'fields',{cols});
fprintf('%s: v0 six-channel archive and 100k prefix SHA-256 verified.\n',key);
end

function sig=unpack_signals(file,n,rec)
% Invert the byte permutation and six integer differences on IEEE-754 bits.
% Use two 32-bit limbs. Each column sum is < 2^51, exact as a MATLAB double.
[~,~,order]=computer;assert(order=='L','Requires a little-endian host');
fid=fopen(file,'rb');assert(fid>=0);buf=fread(fid,inf,'*uint8');fclose(fid);
assert(numel(buf)==n*6*8 && n==400000);
planes=permute(reshape(buf,[n,8,6]),[2,1,3]);
u=reshape(typecast(planes(:),'uint32'),[2,n,6]);
lo=double(reshape(u(1,:,:),n,6));hi=double(reshape(u(2,:,:),n,6));
for j=1:6
    sums=cumsum(lo,1);
    hi=mod(cumsum(hi,1)+floor(sums/2^32),2^32);
    lo=mod(sums,2^32);
end
bits=[uint32(lo(:)).';uint32(hi(:)).'];
sig=reshape(typecast(bits(:),'double'),n,6);
assert(all(isfinite(sig),'all'));
check_sig(sig,rec.sha256);
check_sig(sig(1:100000,:),rec.first100k);
end

function check_sig(x,expected)
md=java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(reshape(x.',[],1),'int8'));
got=reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]);
assert(strcmpi(got,expected),'Decoded v0 signal checksum failed');
end
