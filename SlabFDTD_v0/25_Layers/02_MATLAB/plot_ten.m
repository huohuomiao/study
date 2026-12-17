function plot_ten(out,a,b,P)
% Separate physical profile changes from the solver-vs-theory discrepancy.
ink=[.06 .18 .27];green=[.005 .48 .43];orange=[.82 .26 .075];violet=[.40 .30 .69];
ft='Microsoft YaHei';
fig=figure('Visible','off','Position',[20 20 1290 880],'Color','w','PaperPositionMode','auto',...
    'DefaultAxesFontName',ft,'DefaultTextFontName',ft,'DefaultAxesFontSize',11,'DefaultAxesXColor',ink,'DefaultAxesYColor',ink);
annotation(fig,'textbox',[.061 .927 .91 .062],'String','十层近似与连续梯度    /    同一条密度剖面的两种表示',...
    'FontName',ft,'FontSize',18,'FontWeight','bold','Color',ink,'EdgeColor','none');
annotation(fig,'textbox',[.061 .89 .92 .04],'String','上图放大 20–60 GHz 的透射幅度。下图用十层结果减去连续模型结果，每条线只在同一方法内比较。',...
    'FontName',ft,'FontSize',11,'Color',[.25 .37 .49],'EdgeColor','none');
x=P.GHz;
at=readtable(fullfile(out,a.name,'diagnostic_50MHz.csv'));
bt=readtable(fullfile(out,b.name,'diagnostic_50MHz.csv'));
db=@(v)20*log10(abs(v));
ax=axes(fig,'Position',[.091 .528 .868 .29]);hold(ax,'on');
plot(ax,at.GHz,at.TM_dB,'-','Color',green,'LineWidth',2.1);
plot(ax,x,db(a.T(:,2)),'o','Color',green,'MarkerFaceColor','w','MarkerSize',5.8,'LineWidth',1.6);
plot(ax,bt.GHz,bt.TM_dB,'--','Color',violet,'LineWidth',2.1);
plot(ax,x,db(b.T(:,2)),'s','Color',violet,'MarkerFaceColor','w','MarkerSize',5,'LineWidth',1.4);
xlim(ax,[20 60]);grid(ax,'on');box(ax,'off');ylabel(ax,'透射幅度  (dB)');xlabel(ax,'频率  (GHz)');
sel=x>=19 & x<=61;dense=at.GHz>=20 & at.GHz<=60;
v=[db([a.T(sel,2);b.T(sel,2)]);at.TM_dB(dense);bt.TM_dB(dense)];
ylim(ax,[min(v)-1.6,max(v)+1.6]);
lg=legend(ax,{'十层理论','十层三维','连续理论','连续三维'},'Orientation','horizontal','Box','off');
set(lg,'Units','normalized','Position',[.24 .822 .52 .052]);
for z=1:2
    ax=axes(fig,'Position',[.09+(z-1)*.475 .121 .393 .248]);hold(ax,'on');box(ax,'off');grid(ax,'on');
    if z==1
        y=[P.TM_dB,P.D2_dB,P.D3_dB];ylabel(ax,'十层 − 连续  (dB)');
        title(ax,'幅度差','FontSize',12.5);
    else
        y=[P.TM_deg,P.D2_deg,P.D3_deg];ylabel(ax,'十层 − 连续  (°)');
        title(ax,'相位差','FontSize',12.5);
    end
    plot(ax,x,y(:,1),'-','Color',ink,'LineWidth',2.2);
    plot(ax,x,y(:,2),'--','Color',green,'LineWidth',1.65);
    plot(ax,x,y(:,3),'o','Color',orange,'MarkerFaceColor','w','MarkerSize',4.1,'LineWidth',1.15);
    xlim(ax,[0 110]);xticks(ax,0:10:110);xlabel(ax,'频率  (GHz)');
    yr=[min(y,[],'all'),max(y,[],'all')];ylim(ax,yr+[-1 1]*max(.01,diff(yr))*.09);
    if z==2
        lg=legend(ax,{'理论差值','二维差值','三维差值'},'Orientation','horizontal','Box','off');
        set(lg,'Units','normalized','Position',[.30 .003 .4 .049]);
    end
end
print(fig,fullfile(out,'ten_vs_continuous.png'),'-dpng','-r115');
savefig(fig,fullfile(out,'ten_vs_continuous.fig'));close(fig);
end
