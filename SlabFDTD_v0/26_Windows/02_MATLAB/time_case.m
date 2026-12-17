function A=time_case(V,S,N,oldPath)
% Evaluate nested prefixes. Keep the original FFT selection and TM reference.
% The same vacuum prefix, starting at sample 1, is used in each ratio.
assert(isequal(N,N(1)*[1 2 4]) && size(S.sig,1)==N(end) && size(V.sig,1)==N(end));
assert(any(N==100000));
key=string(S.key);
GHz=(1:2200)'*.05;
[ref50,~,denseCheck]=layer_theory(S.path,GHz*1e9);
assert(isequal(size(ref50),size(GHz)));
old=readtable(fullfile(oldPath,'transmission.csv'));
old50=readtable(fullfile(oldPath,'diagnostic_50MHz.csv'));
assert(max(abs(old50.GHz-GHz))<1e-9 && max(abs(old50.TM_dB-to_db(ref50)))<1e-8);
native=cell(3,1);common=native;dense=native;diagRows=native;extra=native;
original=native;theoryCheck=native;
for i=1:numel(N)
    n=N(i);v=V;s=S;
    v.sig=V.sig(1:n,:);s.sig=S.sig(1:n,:);
    q=compare_layers(v,s);
    w=q.spectrum;
    g=w.GHz;
    if i==1
        f=g;
        assert(all(q.valid),'First reference mask changed');
    end
    % These records have exactly nested DFT bins. No interpolation.
    j=(1:numel(f))'*(n/N(1));
    assert(max(abs(g(j)-f))<1e-10 && all(q.valid(j)),'Different fixed frequencies');
    if i==1,t0=q.theory;end
    assert(max(abs(q.theory(j)-t0))<1e-9);
    native{i}=stamp(w,key,n);
    common{i}=native{i}(j,:);
    original{i}=stamp(q.metrics,key,n);
    theoryCheck{i}=stamp(q.checks,key,n);
    extra{i}=stamp(q.extra,key,n);
    % Zero padding for fixed 50 MHz sampling of the finite records.
    % Use the raw, uncentered waves off-grid as in the previous batch.
    [ratio,level]=fine_grid(s.sig(:,1:2),v.sig(:,1:2),s.dt,numel(GHz));
    [hit,loc]=ismember(round(q.fq,8),round(GHz,8));
    maxDFT=max(abs(q.direct(hit,1:2,3)-ratio(loc(hit),:)),[],'all');
    maxTM=max(abs(q.tm(hit)-ref50(loc(hit))));
    assert(nnz(hit)>=114 && max(maxDFT,maxTM)<1e-8,'Padded FFT check');
    b=ratio(:,1);c=ratio(:,2);
    d=table(GHz,level(:,1),level(:,2),to_db(ref50),to_db(b),to_db(c),to_deg(ref50),to_deg(b),to_deg(c), ...
        to_db(b./ref50),to_db(c./ref50),to_db(c./b),to_deg(b./ref50),to_deg(c./ref50),to_deg(c./b), ...
        real(ref50),imag(ref50),real(b),imag(b),real(c),imag(c),'VariableNames', ...
        {'GHz','ref2_dB','ref3_dB','TM_dB','D2_dB','D3_dB','TM_deg','D2_deg','D3_deg',...
        'D2_minus_TM_dB','D3_minus_TM_dB','D3_minus_D2_dB','D2_minus_TM_deg','D3_minus_TM_deg','D3_minus_D2_deg',...
        'TM_re','TM_im','D2_re','D2_im','D3_re','D3_im'});
    dense{i}=stamp(d,key,n);
    tail=@(X)max(abs(X(floor(n*.9)+1:n,:)),[],1)./max(abs(X(1:n,:)),[],1);
    p=tail(s.sig);r=tail(v.sig);
    diagRows{i}=table(key,n,n*s.dt*1e9,g(1),numel(g),nnz(q.valid),numel(j),min(w.ref3_dB),min(w.ref2_dB), ...
        p(1),p(2),p(4),p(5),r(1),r(2),nnz(hit),maxDFT,maxTM,q.checks.slices(end), ...
        'VariableNames',{'model','steps','duration_ns','df_GHz','all_bins','valid_bins','common_bins','min_ref3_dB','min_ref2_dB', ...
        'D2_B_tail','D3_B_tail','D2_A_tail','D3_A_tail','vac_D2_B_tail','vac_D3_B_tail','direct_count','direct_complex_max','TM_max','theory_slices'});
    if n==100000
        assert(height(old)==height(w) && isequal(logical(old.valid),q.valid));
        cols={'GHz','TM_re','TM_im','D2_re','D2_im','D3_re','D3_im','aligned_re','aligned_im'};
        check100=max(abs(w{:,cols}-old{:,cols}),[],'all');
        cols={'TM_dB','D2_dB','D3_dB','D2_minus_TM_deg','D3_minus_TM_deg'};
        check50=max(abs(d{:,cols}-old50{:,cols}),[],'all');
        assert(check100<1e-10 && check50<1e-8,'100k spectrum disagrees with Z01');
    end
end
A.name=key;A.N=N;A.dt=S.dt;
A.native=vertcat(native{:});A.common=vertcat(common{:});A.dense=vertcat(dense{:});
A.native_metrics=vertcat(original{:});A.direct=vertcat(extra{:});
A.diagnostics=vertcat(diagRows{:});A.theory=vertcat(theoryCheck{:});A.theory50=denseCheck;
A.legacy=table(key,check100,check50,'VariableNames',{'model','max_native_delta','max_50MHz_delta'});
[A.metrics,A.changes,A.trends]=time_metrics(A);
A.endpoints=A.dense(ismember(A.dense.GHz,[.05,110]),:);
A.focus=A.common(ismember(round(A.common.GHz,6),[2.112,4.224,38.016,44.352,46.464,48.576,50.688,52.800]),:);
end

function out=stamp(t,k,n)
if ~ismember('model',t.Properties.VariableNames)
    t=addvars(t,repmat(k,height(t),1),'Before',1,'NewVariableNames','model');
end
out=addvars(t,repmat(n,height(t),1),'After','model','NewVariableNames','steps');
end

function [t,lev]=fine_grid(x,v,dt,m)
N=round(1/(50e6*dt));
assert(N==4224000 && size(v,1)<=N && abs(1/(dt*N)-50e6)<1e-6);
t=complex(zeros(m,2));lev=zeros(m,2);
for k=1:2
    a=fft(x(:,k),N);a=a(2:m+1);
    b=fft(v(:,k),N);b=b(2:m+1);
    t(:,k)=a./b;lev(:,k)=to_db(b/max(abs(b)));
end
assert(all(isfinite(t) & abs(t)>0,'all') && all(lev>=-40,'all'));
end

function u=to_db(x)
u=20*log10(abs(x));
end
function u=to_deg(x)
u=angle(x)*180/pi;
end
