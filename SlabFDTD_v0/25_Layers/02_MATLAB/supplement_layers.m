function [B,J]=supplement_layers(C,out)
% Fixed, common frequency ranges, with the full-band result left unchanged.
% Also compare the 10-piece coarse approximation against its smooth parent.
idx=cell(numel(C),1);
keys=strings(numel(C),1);
for i=1:numel(C)
    q=C{i};s=q.spectrum;keys(i)=q.name;
    assert(isequal(q.f,C{1}.f) && isequal(q.valid,C{1}.valid),'Unequal bins');
    e=[s.D2_minus_TM_dB,s.D3_minus_TM_dB,s.D2_minus_TM_deg,s.D3_minus_TM_deg];
    low=q.valid & s.GHz<10; hi=q.valid & s.GHz>=30;
    window=[s.D2_window_dB,s.D3_window_dB,s.D2_window_deg,s.D3_window_deg];
    weight=100*sum(e(low,:).^2,1)./max(realmin,sum(e(q.valid,:).^2,1));
    h=sqrt(mean(e(hi,:).^2,1));span=max(abs(window(hi,:)),[],1);
    idx{i}=table(keys(i),nnz(q.valid),nnz(low),nnz(hi),min(s.GHz(hi)),max(s.GHz(hi)),...
        weight(1),weight(2),weight(3),weight(4),h(1),h(2),h(3),h(4),span(1),span(2),span(3),span(4),...
        'VariableNames',{'model','total_bins','bins_lt10','bins_ge30','first_ge30_GHz','last_GHz', ...
        'D2_dB_sqerr_lt10_pct','D3_dB_sqerr_lt10_pct','D2_deg_sqerr_lt10_pct','D3_deg_sqerr_lt10_pct',...
        'D2_ge30_dB','D3_ge30_dB','D2_ge30_deg','D3_ge30_deg',...
        'max_D2_window_ge30_dB','max_D3_window_ge30_dB','max_D2_window_ge30_deg','max_D3_window_ge30_deg'});
end
B=vertcat(idx{:});writetable(B,fullfile(out,'band_sensitivity.csv'));
J=table;
if ~any(keys=="ten") || ~any(keys=="continuous"),return,end
a=C{find(keys=="ten",1)};b=C{find(keys=="continuous",1)};
if ~isequal(a.model.nu,b.model.nu) || a.model.hasRamp || ~b.model.hasRamp || size(a.model.rows,1)~=10 || ...
        any(a.model.rows(:,1)~=15) || max(abs(a.model.rows(:,2)./mean(reshape(b.model.ne,15,10))'-1))>1e-10
    return
end
g=a.f/1e9;
R=[a.theory./b.theory a.T(:,1:2)./b.T(:,1:2)];
R=[R R(:,2)./R(:,1) R(:,3)./R(:,1)];
db=20*log10(abs(R));deg=angle(R)*180/pi;
P=array2table([g a.valid db deg],'VariableNames',{'GHz','valid','TM_dB','D2_dB','D3_dB','D2_delta_minus_TM_dB','D3_delta_minus_TM_dB',...
    'TM_deg','D2_deg','D3_deg','D2_delta_minus_TM_deg','D3_delta_minus_TM_deg'});
writetable(P,fullfile(out,'ten_vs_continuous.csv'));
ix=find(a.valid);[~,ia]=max(abs(db(ix,:)));[~,ip]=max(abs(deg(ix,:)));
ia=ix(ia);ip=ix(ip);k=(1:5)';
J=table(["TM";"D2";"D3";"D2_minus_TM";"D3_minus_TM"],sqrt(mean(db(ix,:).^2))',sqrt(mean(deg(ix,:).^2))',...
    g(ia),db(sub2ind(size(db),ia,k)),g(ip),deg(sub2ind(size(deg),ip,k)),...
    'VariableNames',{'comparison','RMSE_dB','RMSE_deg','max_amp_GHz','signed_amp_dB','max_phase_GHz','signed_phase_deg'});
writetable(J,fullfile(out,'ten_vs_continuous_metrics.csv'));
bounds=[0 10;10 30;30 60;60 90;90 110;60 110];
bands=cell(6,1);
for j=1:6
    sel=a.valid & g>=bounds(j,1) & g<bounds(j,2);
    if ~any(sel),continue;end
    bands{j}=[bounds(j,:),min(g(sel)),max(g(sel)),nnz(sel),sqrt(mean(db(sel,1:3).^2)),sqrt(mean(deg(sel,1:3).^2))];
end
ranges=array2table(vertcat(bands{:}),'VariableNames',{'lo_GHz','hi_GHz','first_GHz','last_GHz','bins','TM_dB','D2_dB','D3_dB','TM_deg','D2_deg','D3_deg'});
writetable(ranges,fullfile(out,'ten_vs_continuous_bands.csv'));
plot_ten(out,a,b,P);
end
