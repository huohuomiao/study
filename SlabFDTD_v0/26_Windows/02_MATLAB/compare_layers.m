function Q=compare_layers(V,S)
% Both inputs are checked read_scene outputs, sampled at the same points.
assert(strcmp(V.key,'vacuum') && ~strcmp(S.key,'vacuum'));
N=size(V.sig,1);dt=V.dt;
assert(N>=25000 && isequal(size(S.sig),size(V.sig)) && dt==S.dt && V.dl==S.dl && ...
    isequal(V.fields,S.fields) && strcmp(S.status.exe_sha256,V.status.exe_sha256),'Pair mismatch');
x=rmfield(V.geom,{'d2_Ne0','d2_wp'});y=rmfield(S.geom,{'d2_Ne0','d2_wp'});assert(isequal(x,y));
t=(0:N-1)'*dt;
X=[S.sig,V.sig];Y=fft(X-mean(X,1));
ff=(0:N-1)'/(N*dt);ix=find(ff>=50e6 & ff<=110e9);
f=ff(ix);GHz=f/1e9;Y=Y(ix,:);
T=Y(:,1:3)./Y(:,7:9);
R=Y(:,4:6)./Y(:,10:12)-1;
assert(all(isfinite(T) & abs(T)>0,'all') && all(isfinite(R),'all'));
db=@(x)20*log10(max(realmin,abs(x)));deg=@(x)angle(x)*180/pi;
ref=db(Y(:,7:9));ref=ref-max(ref,[],1);
valid=ref(:,2)>=-40;
assert(nnz(valid)>2,'Too few native bins');
% Use direct, non-demeaned Fourier integrals for off-grid diagnostics only.
fq=unique([.05;.1;.2;.5;(1:110)';GHz]);
[hit,loc]=ismember(GHz,fq);assert(all(hit));
[tm,tg,checks]=layer_theory(S.path,fq*1e9);
u=tm(loc);ug=tg(loc);
cuts=floor(N*[.5,.75,1]);
Z=complex(zeros(length(fq),6,numel(cuts)));
for z=1:numel(cuts)
    it=1:cuts(z);
    nb=max(1,min(16,floor(2e6/cuts(z))));
    for i=1:nb:numel(fq)
        j=i:min(i+nb-1,numel(fq));
        Z(j,:,z)=exp((-2i*pi*1e9*fq(j))*t(it).')*X(it,[1:3 7:9]);
    end
end
Td=Z(:,1:3,:)./Z(:,4:6,:);
assert(all(isfinite(Td),'all') && max(abs(T-Td(loc,:,3)),[],'all')<1e-8,'Raw Fourier and FFT disagree');
W=Td(:,:,3)./Td(:,:,2);w=W(loc,:);
extra=table(fq,db(tm),db(tg),db(Td(:,1,1)),db(Td(:,1,2)),db(Td(:,1,3)),db(Td(:,2,1)),db(Td(:,2,2)),db(Td(:,2,3)), ...
    db(Td(:,1,3)./tm),db(Td(:,2,3)./tm),deg(Td(:,1,3)./tm),deg(Td(:,2,3)./tm), ...
    db(W(:,1)),db(W(:,2)),deg(W(:,1)),deg(W(:,2)), ...
    'VariableNames',{'GHz','TM_dB','TM_grid_dB','D2_half_dB','D2_75pct_dB','D2_full_dB','D3_half_dB','D3_75pct_dB','D3_full_dB',...
    'D2_minus_TM_dB','D3_minus_TM_dB','D2_minus_TM_deg','D3_minus_TM_deg','D2_window_dB','D3_window_dB','D2_window_deg','D3_window_deg'});
ratio=[T(:,1)./u T(:,2)./u T(:,2)./T(:,1) T(:,3)./u T(:,2)./T(:,3) T(:,3)./T(:,1) T(:,1)./ug T(:,2)./ug ug./u];
err=db(ratio);ep=deg(ratio);
names=["D2-TM";"D3-TM";"D3-D2";"D2aligned-TM";"D3-D2aligned";"D2aligned-D2";"D2-gridTM";"D3-gridTM";"gridTM-TM"];
j=find(valid);
[~,a]=max(abs(err(j,:)),[],1);[~,b]=max(abs(ep(j,:)),[],1);
ai=j(a);bi=j(b);k=(1:numel(names))';
M=table(repmat(string(S.key),numel(names),1),names,repmat(nnz(valid),numel(names),1), ...
    sqrt(mean(err(valid,:).^2,1))',sqrt(mean(ep(valid,:).^2,1))',mean(err(valid,:),1)', ...
    GHz(ai),err(sub2ind(size(err),ai,k)),GHz(bi),ep(sub2ind(size(ep),bi,k)), ...
    'VariableNames',{'model','comparison','bins','RMSE_dB','RMSE_deg','mean_error_dB','worst_amp_GHz','signed_worst_dB','worst_phase_GHz','signed_worst_deg'});
% Band diagnostics, equal weight per native bin, without a second filter.
e=[.05 10 30 60 90 110];band=cell(1,5);
for g=1:5
    m=valid & GHz>=e(g) & (GHz<e(g+1) | (g==5 & GHz<=e(g+1)));
    if ~any(m),continue;end
    % Average across frequency even if this band holds only one sample.
    freq=GHz(m);v=w(m,1:2);a=sqrt(mean(err(m,1:2).^2,1));b=sqrt(mean(ep(m,1:2).^2,1));
    change=max(abs(db(v)),[],1);angleChange=max(abs(deg(v)),[],1);
    band{g}=table(string(S.key),e(g),e(g+1),numel(freq),min(freq),max(freq),a(1),a(2),b(1),b(2),change(1),change(2),angleChange(1),angleChange(2), ...
        'VariableNames',{'model','lo_GHz','hi_GHz','bins','first_GHz','last_GHz','D2_RMSE_dB','D3_RMSE_dB','D2_RMSE_deg','D3_RMSE_deg', ...
        'max_D2_window_dB','max_D3_window_dB','max_D2_window_deg','max_D3_window_deg'});
end
bands=vertcat(band{~cellfun(@isempty,band)});
assert(sum(bands.bins)==nnz(valid));
U=table(GHz,valid,ref(:,1),ref(:,2),db(u),db(ug),db(T(:,1)),db(T(:,2)),db(T(:,3)),deg(u),deg(ug),deg(T(:,1)),deg(T(:,2)),deg(T(:,3)), ...
    err(:,1),err(:,2),err(:,3),ep(:,1),ep(:,2),ep(:,3),db(w(:,1)),db(w(:,2)),deg(w(:,1)),deg(w(:,2)), ...
    real(u),imag(u),real(T(:,1)),imag(T(:,1)),real(T(:,2)),imag(T(:,2)),real(T(:,3)),imag(T(:,3)), ...
    'VariableNames',{'GHz','valid','ref2_dB','ref3_dB','TM_dB','gridTM_dB','D2_dB','D3_dB','aligned_dB','TM_deg','gridTM_deg','D2_deg','D3_deg','aligned_deg',...
    'D2_minus_TM_dB','D3_minus_TM_dB','D3_minus_D2_dB','D2_minus_TM_deg','D3_minus_TM_deg','D3_minus_D2_deg','D2_window_dB','D3_window_dB','D2_window_deg','D3_window_deg',...
    'TM_re','TM_im','D2_re','D2_im','D3_re','D3_im','aligned_re','aligned_im'});
tail=max(abs(S.sig(floor(N*.9)+1:end,:)),[],1)./max(abs(S.sig),[],1);
l2=[norm(S.sig(:,2)-S.sig(:,1))/norm(S.sig(:,1)),norm(S.sig(:,2)-S.sig(:,3))/norm(S.sig(:,3))];
H=table(string(S.key),size(S.model.rows,1),S.model.meanNe,min(S.model.ne),max(S.model.ne),min(S.model.nu),max(S.model.nu), ...
    tail(1),tail(2),l2(1),l2(2),max(abs(db(w(valid,1)))),max(abs(db(w(valid,2)))),max(abs(deg(w(valid,1)))),max(abs(deg(w(valid,2)))), ...
    S.status.elapsed_s,checks.slices(end),checks.max_change_dB(end),checks.max_change_deg(end), ...
    'VariableNames',{'model','segments','mean_Ne','min_Ne','max_Ne','min_nu_Hz','max_nu_Hz','D2_tail_ratio','D3_tail_ratio','L2_B_231','L2_B_aligned', ...
    'max_D2_window_dB','max_D3_window_dB','max_D2_window_deg','max_D3_window_deg','elapsed_s','theory_slices','last_refine_dB','last_refine_deg'});
Q=struct('name',S.key,'model',S.model,'dt',dt,'N',N,'f',f,'valid',valid,'T',T,'R',R,'theory',u,'gridTheory',ug,...
    'metrics',M,'bands',bands,'spectrum',U,'extra',extra,'diagnostics',H,'checks',checks,'fq',fq,'cuts',cuts,'direct',Td,'tm',tm,'tmGrid',tg);
end
