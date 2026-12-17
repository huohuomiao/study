function report = verify_mask(binPath)
% Read-only audit for the original three-layer material mask.
% The archive in 00_Original contains model_plasma/8/Model_obj.bin.
arguments
    binPath (1,:) char = 'D:\work\twoup\11TETM\03feijunyun\CudaRuntime1\model_plasma\8\Model_obj.bin'
end
fid=fopen(binPath,'rb','ieee-le'); assert(fid>=0,'Please supply the extracted Model_obj.bin path.');
closeIt=onCleanup(@() fclose(fid));
N=fread(fid,1,'uint64'); assert(N==602^3,'Unexpected binary count.');
expected=ones(602,602);
expected(151:452,1:601)=4; % MATLAB arrays index z first, then y
np=0; bad=0;
for ix=0:601
    if ix==601, expected(:)=1;end
    [slice,count]=fread(fid,[602,602],'double');
    assert(count==602^2,'Incomplete volume at zero-based x=%d',ix);
    np=np+nnz(slice==4);bad=bad+nnz(slice~=expected);
end
assert(isempty(fread(fid,1,'uint8')),'Trailing bytes in model');
report=struct('path',binPath,'total',N,'plasma_count',np,'mismatches',bad);
disp(report);
assert(bad==0 && np==601^2*302,'Mask differs from the Case001 geometry');
end
