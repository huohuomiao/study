function plot_case001(out,name,t,sig,ghz,valid,T0,T2,T3,da,dp,ref3,ref2,D)
% One consistent set of overlays and signed errors for archived and live pairs.
ink=[.09 .16 .26]; ocean=[.01 .36 .68]; teal=[0 .55 .48]; orange=[.88 .31 .08];
font='Microsoft YaHei'; fs=12;
lab={'TM 理论','二维 Ey','三维 Ex'};
if strcmp(name,'historical'), label='存档复算';else,label=strrep(name,'_',' ');end
amp=@(x)20*log10(max(abs(x),realmin));
for phase=0:1
    f=canvas();
    ax=axes(f,'Position',[.086 .465 .885 .401]); hold(ax,'on');
    if ~phase
        y=amp([T0 T2 T3]); err=da; unit='dB'; metric='透射幅度'; file='transmission'; 
    else
        y=unwrap(angle([T0 T2 T3]),[],1)*180/pi;
        y=y-360*round((y(1,:)-y(1,1))/360);
        err=dp;unit='°';metric='透射相位'; file='phase';
    end
    titleline(f,[metric '    /    三层平板，45° 入射，TM'],...
        sprintf('%s     ·     同一透射侧探针以真空场归一化     ·     原生频点 %d 个',label,nnz(valid)));
    plot(ax,ghz,y(:,1),'-','LineWidth',2.7,'Color',ink);
    plot(ax,ghz,y(:,2),'--','LineWidth',1.7,'Color',teal);
    plot(ax,ghz,y(:,3),'o','MarkerSize',5,'LineWidth',1.35,'Color',orange,'MarkerFaceColor','w');
    if any(~valid),plot(ax,ghz(~valid),y(~valid,3),'x','Color',[.7 .7 .7]);end
    decorate(ax); ylabel(ax,[metric '  (' unit ')']);
    legend(ax,lab,'Location','best','Orientation','horizontal','Box','off');
    xlim(ax,[0 110]);xticks(ax,0:10:110);xticklabels(ax,{});
    a=axes(f,'Position',[.086 .11 .885 .263]);hold(a,'on');
    yline(a,0,'-','Color',[.42 .46 .55],'HandleVisibility','off');
    plot(a,ghz,err(:,1),'--','LineWidth',1.5,'Color',teal);
    plot(a,ghz,err(:,2),'-o','LineWidth',1.35,'Color',orange,'MarkerSize',3.4);
    plot(a,ghz,err(:,3),':','LineWidth',1.5,'Color',ocean);
    ylabel(a,['差值  (' unit ')']);xlabel(a,'频率  (GHz)');xlim(a,[0 110]);xticks(a,0:10:110);
    decorate(a);
    leg=legend(a,{'二维 − 理论','三维 − 理论','三维 − 二维'},'Orientation','horizontal','Box','off');
    set(leg,'Units','normalized','Position',[.16 .375 .67 .066]);
    emit(f,file);
end
f=canvas();
titleline(f,'探针波形    /    三维主分量 Ex',[label '     ·     同一网格与时间轴，保留原始幅值     ·     波从高 k 向低 k 传播']);
for m=1:2
    a=axes(f,'Position',[.084 .545-(m-1)*.423 .885 .288]); hold(a,'on');
    cols=[5 6;1 2]; 
    plot(a,t*1e12,sig(:,cols(m,2)),'--','Color',ocean,'LineWidth',1.7);
    plot(a,t*1e12,sig(:,cols(m,1)),'-','Color',orange,'LineWidth',1.45);
    if m==1
        plot(a,t*1e12,sig(:,5)-sig(:,6),':','Color',teal,'LineWidth',1.35);
        title(a,'A    入射侧 k = 292     /     第 20 列','FontSize',13);
        legend(a,{'真空入射场','有等离子体的总场','差场'},'Box','off','Location','northeast');
    else
        title(a,'B    透射侧 k = 42     /     第 14 列','FontSize',13);
        legend(a,{'真空参考场','等离子体透射场'},'Box','off','Location','southeast');
        xlabel(a,'时间  (ps)');
    end
    vals=sig(:,cols(m,:)); if m==1, vals(:,3)=sig(:,5)-sig(:,6);end
    limits=[min(vals,[],'all'),max(vals,[],'all')];
    ylim(a,limits+[-1 1]*max(diff(limits),1e-10)*.08);
    xlim(a,[0 max(t)*1e12]);ylabel(a,'Ex  (V/m)');decorate(a);
end
emit(f,'waveforms');
f=canvas();
titleline(f,'频谱与低频诊断    /    时窗对结果的影响',[label '     ·     指定频率直接求和，不去均值     ·     下图含补充频点，仅用于检查']);
a=axes(f,'Position',[.085 .572 .883 .285]);hold(a,'on');
plot(a,ghz,ref2,'--','LineWidth',1.8,'Color',teal);
plot(a,ghz,ref3,'o-','LineWidth',1.3,'Color',ocean,'MarkerSize',3.5);
yline(a,-40,'--','E03 参考阈值','LabelVerticalAlignment','top','Color',[.35 .42 .54],'LineWidth',1.3);
ylim(a,[min(-48,min([ref2;ref3])-3) 3]);xlim(a,[0 110]);xticks(a,0:10:110);
legend(a,{'二维真空','三维真空'},'Location','northeast','Box','off');decorate(a);
ylabel(a,'参考谱相对峰值  (dB)');xlabel(a,'频率  (GHz)');
a=axes(f,'Position',[.085 .117 .883 .29]);hold(a,'on');
v=D.GHz<=10;
plot(a,D.GHz(v),D.TM_dB(v),'-','Color',ink,'LineWidth',2.2);
plot(a,D.GHz(v),D.D3_half_dB(v),'d--','Color',teal,'LineWidth',1.3);
plot(a,D.GHz(v),D.D3_75pct_dB(v),'s:','Color',ocean,'LineWidth',1.45);
plot(a,D.GHz(v),D.D3_full_dB(v),'o-','Color',orange,'LineWidth',1.4);
set(a,'XScale','log');xlim(a,[.045 11]);xticks(a,[.05 .1 .2 .5 1 2 5 10]);
xticklabels(a,{'0.05','0.1','0.2','0.5','1','2','5','10'});
ylabel(a,'三维透射幅度  (dB)');xlabel(a,'频率  (GHz，对数刻度)');decorate(a);
leg=legend(a,{'TM 理论','前 50%','前 75%','全时窗'},'Orientation','horizontal','Box','off');
set(leg,'Units','normalized','Position',[.16 .413 .67 .061]);emit(f,'spectrum_check');
    function f=canvas()
        f=figure('Visible','off','Color','w','Position',[60 60 1220 800],...
           'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',fs);
    end
    function titleline(f,main,sub)
        annotation(f,'textbox',[.069 .927 .91 .062],'String',main,'FontName',font,'FontSize',19,...
           'FontWeight','bold','Color',ink,'EdgeColor','none','VerticalAlignment','middle','Interpreter','none');
        annotation(f,'textbox',[.07 .875 .91 .056],'String',sub,'FontName',font,'FontSize',11.5,...
           'Color',[.29 .38 .49],'EdgeColor','none','VerticalAlignment','middle','Interpreter','none');
    end
    function decorate(a)
        grid(a,'on');set(a,'Box','off','TickDir','out','GridAlpha',.12,'XColor',ink,'YColor',ink,'LineWidth',.85);
    end
    function emit(f,nm)
        set(f,'PaperPositionMode','auto');print(f,fullfile(out,[nm '.png']),'-dpng','-r126');
        savefig(f,fullfile(out,[nm '.fig']));
        close(f);
    end
end
