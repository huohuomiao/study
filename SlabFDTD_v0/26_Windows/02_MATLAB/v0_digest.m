function v0_digest(file,expected,n)
% Check a file or its first n bytes against the recorded SHA-256.
if nargin<3,n=inf;end
fid=fopen(file,'rb');assert(fid>=0,'Cannot open %s',file);
guard=onCleanup(@()fclose(fid));
md=java.security.MessageDigest.getInstance('SHA-256');
while n>0
    a=fread(fid,min(2^20,n),'*int8');
    if isempty(a),break;end
    md.update(a);n=n-numel(a);
end
assert(isinf(n) || n==0,'Short file: %s',file);
got=reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]);
assert(strcmpi(got,expected),'SHA-256 mismatch: %s',file);
end
