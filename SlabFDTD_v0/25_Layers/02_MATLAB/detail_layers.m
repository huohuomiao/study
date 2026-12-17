function detail_layers(out,C)
% Supplement only: evaluate the same finite records on 0.05:0.05:110 GHz.
% Zero padding samples the DTFT and does not create independent frequencies.
dGHz=.05;
ff=(1:2200)'*dGHz;
nfft=round(1/(C{1}.dt*dGHz*1e9));
assert(nfft>=C{1}.N && abs(1/(C{1}.dt*nfft)/(dGHz*1e9)-1)<1e-12);
db=@(x)20*log10(max(realmin,abs(x)));
deg=@(x)180/pi*angle(x);
names=strings(numel(C),1);stats=cell(numel(C),1);
for j=1:numel(C)
    q=C{j};names(j)=q.name;
    path=fullfile(out,q.name);
    file=fullfile(out,'..',q.name,'model.csv');
    z=load(fullfile(path,'result.mat'),'plasma','vacuum');
    [tm,tg,check]=layer_theory(file,ff*1e9);
    assert(check.slices(end)==q.checks.slices(end));
    fullT=finite_transfer(z,q.N,nfft,numel(ff));
    partial=finite_transfer(z,floor(.75*q.N),nfft,numel(ff));
    [hit,ix]=ismember(round(q.fq,9),round(ff,9));
    % Compare the off-grid FFT against direct summation on the common samples.
    orig=q.direct(hit,1:2,3);
    err=max(abs(orig-fullT(ix(hit),:)),[],'all');
    err75=max(abs(q.direct(hit,1:2,2)-partial(ix(hit),:)),[],'all');
    tmerr=max(abs(q.tm(hit)-tm(ix(hit))));
    assert(nnz(hit)>=114 && max([err err75 tmerr])<1e-8,'Supplemental grid consistency failed');
    W=fullT./partial;
    D=table(ff,db(tm),db(tg),db(fullT(:,1)),db(fullT(:,2)),deg(tm),deg(fullT(:,1)),deg(fullT(:,2)),...
       db(fullT(:,1)./tm),db(fullT(:,2)./tm),deg(fullT(:,1)./tm),deg(fullT(:,2)./tm),db(W(:,1)),db(W(:,2)),deg(W(:,1)),deg(W(:,2)),...
       'VariableNames',{'GHz','TM_dB','gridTM_dB','D2_dB','D3_dB','TM_deg','D2_deg','D3_deg','D2_minus_TM_dB','D3_minus_TM_dB',...
       'D2_minus_TM_deg','D3_minus_TM_deg','D2_window_dB','D3_window_dB','D2_window_deg','D3_window_deg'});
    writetable(D,fullfile(path,'diagnostic_50MHz.csv'));
    writetable(check,fullfile(path,'diagnostic_50MHz_theory_check.csv'));
    % Only quantify departure from a straight line drawn between native nodes.
    inside=ff>q.spectrum.GHz(1) & ff<q.spectrum.GHz(end);
    line=interp1(q.spectrum.GHz,q.spectrum.TM_dB,ff(inside),'linear');
    delta=D.TM_dB(inside)-line;
    [~,u]=max(abs(delta));h=find(inside);pos=h(u);
    stats{j}=table(names(j),nfft,nnz(hit),err,err75,tmerr,ff(pos),delta(u),...
        'VariableNames',{'model','padded_N','common_points','max_direct_diff_abs','max_direct_75pct_diff_abs','max_TM_diff_abs','largest_chord_gap_GHz','theory_minus_linear_join_dB'});
end
A=vertcat(stats{:});writetable(A,fullfile(out,'diagnostic_50MHz_checks.csv'));
% The official statistics always use native FFT bins.
font='Microsoft YaHei';ink=[.07 .19 .28];teal=[.02 .50 .42];orange=[.85 .28 .07];
labels=names;labels(names=="uniform")="均匀";labels(names=="three")="三层";labels(names=="ten")="十层";labels(names=="continuous")="连续梯度";
nc=min(2,numel(C));nr=ceil(numel(C)/nc);hh=195+nr*355;
fig=figure('Visible','off','Position',[10 10 1330 hh],'Color','w','DefaultTextFontName',font,'DefaultAxesFontName',font,...
    'DefaultAxesFontSize',11,'DefaultAxesXColor',ink,'DefaultAxesYColor',ink,'PaperPositionMode','auto');
annotation(fig,'textbox',[.06 1-55/hh .91 43/hh],'String','频点之间的透射幅度    /    50 MHz 取样间隔',...
    'FontName',font,'FontSize',18,'FontWeight','bold','Color',ink,'EdgeColor','none');
annotation(fig,'textbox',[.06 1-95/hh .93 36/hh],'String',sprintf(...
    '实线和虚线为理论或同一时域记录的细取点。空心圆标出三维原生 FFT 点，间隔 %.3f GHz。加密取点不能提高独立分辨率。',1e-9/(C{1}.dt*C{1}.N)),...
    'FontName',font,'FontSize',11,'Color',[.25 .37 .49],'EdgeColor','none');
lay=tiledlayout(fig,nr,nc,'TileSpacing','compact','Padding','loose');lay.Units='normalized';lay.OuterPosition=[.01 .005 .98 1-100/hh];
for j=1:numel(C)
    D=readtable(fullfile(out,C{j}.name,'diagnostic_50MHz.csv'));
    ax=nexttile(lay);hold(ax,'on');box(ax,'off');grid(ax,'on');
    plot(ax,D.GHz,D.TM_dB,'-','Color',ink,'LineWidth',2.6);
    plot(ax,D.GHz,D.D2_dB,'--','Color',teal,'LineWidth',1.6);
    plot(ax,D.GHz,D.D3_dB,'-','Color',orange,'LineWidth',1.15);
    plot(ax,C{j}.spectrum.GHz,C{j}.spectrum.D3_dB,'o','MarkerSize',3.6,'MarkerFaceColor','w','Color',orange,'LineWidth',1.1);
    title(ax,labels(j),'Interpreter','none');xlim(ax,[0 110]);xticks(ax,0:10:110);
    lim=[min([D.TM_dB;D.D2_dB;D.D3_dB]) max([D.TM_dB;D.D2_dB;D.D3_dB])];ylim(ax,lim+[-1 1]*max(.1,diff(lim))*.08);
    ylabel(ax,'幅度  (dB)');if j>numel(C)-nc,xlabel(ax,'频率  (GHz)');end
    if j==1
        lg=legend(ax,{'TM 理论','二维细取点','三维细取点','三维原生频点'},'Box','off','Orientation','horizontal');
        lg.Layout.Tile='south';
    end
end
print(fig,fullfile(out,'diagnostic_50MHz.png'),'-dpng','-r115');savefig(fig,fullfile(out,'diagnostic_50MHz.fig'));close(fig);
end
function T=finite_transfer(S,n,nfft,m)
T=complex(zeros(m,2));
for j=1:2
    p=fft(S.plasma(1:n,j),nfft);p=p(2:m+1);
    v=fft(S.vacuum(1:n,j),nfft);v=v(2:m+1);
    T(:,j)=p./v;
end
assert(all(isfinite(T),'all'));
end
