function plot_layers(out,C)
% Editable MATLAB figures and paired PNG exports.
names=string(cellfun(@(q)q.name,C,'UniformOutput',false));
labels=names;labels(names=="uniform")="均匀";labels(names=="three")="三层";labels(names=="ten")="十层";labels(names=="continuous")="连续梯度";
ink=[.075 .18 .285];teal=[.01 .48 .44];orange=[.84 .275 .09];slate=[.27 .365 .53];
pal=[ink;orange;teal;[.45 .31 .70];lines(max(1,numel(C)))];
font='Microsoft YaHei';n=numel(C);
fig=create(1280,670);ax=axes(fig,'Position',[.093 .16 .68 .68]);hold(ax,'on');
mm=.006813465*1000;xp=linspace(0,mm,151);
for j=1:n
    q=C{j};P=q.model;col=pal(j,:);
    if P.hasRamp
        x=[];z=[];total=0;
        for a=1:size(P.rows,1)
            r=P.rows(a,:);s=linspace(0,1,401);
            x=[x;mm*(total+r(1)*s')/150];z=[z;r(3)+(r(2)-r(3))*(1-s').^r(4)]; %#ok<AGROW>
            total=total+r(1);
        end
        plot(ax,x,z/1e19,'Color',col,'LineWidth',2.3,'DisplayName',labels(j));
    else
        stairs(ax,xp,[P.ne;P.ne(end)]/1e19,'Color',col,'LineWidth',2.3,'DisplayName',labels(j));
    end
end
xlim(ax,[0 mm]);yr=ylim(ax);ylim(ax,[0 max(yr(2)*1.05,eps)]);
xticks(ax,0:mm/6:mm);xtickformat(ax,'%.3f');
xlabel(ax,'从平板低 z 端起算的距离  (mm)');ylabel(ax,'电子密度  (10^{19} m^{-3})');
sty(ax);
lg=legend(ax,'Box','off','Interpreter','none');lg.Units='normalized';lg.Position=[.793 .48 .187 .3];
head(fig,'模型剖面   /   沿 z 方向的电子密度','左端为透射侧 B，右端为入射侧 A。波从右向左入射。曲线为输入剖面，CUDA 使用各网格区间的密度均值。');
dump(fig,'model_profiles');
for idx=1:4
    files={'transmission','phase','errors','window'};
    titles={'透射幅度与 TM 理论','透射相位与 TM 理论','相对 TM 理论的带符号误差','三维透射系数对时窗的敏感性'};
    sub={'透射侧同一探针用真空场归一化，圆点表示三维计算，横轴为原生 FFT 频率。',...
        '相位按频率展开，误差统计使用复数比值的主辐角。', ...
        '左列为幅度差，右列为相位差。横向虚线标出零误差。',...
        '全记录减前 75% 记录的三维结果。在同一频率直接求和，含 50 MHz 和 110 GHz 补充点。'};
    nc=2;nr=ceil(n/2);if idx>2,nr=n;end
    if n==1 && idx<3,nc=1;end
    h=190+nr*(235+125*(idx<3));fig=create(1310,max(530,h));
    head(fig,titles{idx},sub{idx});
    lay=tiledlayout(fig,nr,nc,'TileSpacing','compact','Padding','loose');
    lay.Units='normalized';lay.OuterPosition=[.012 .004 .976 1-100/max(530,h)];
    for j=1:n
        q=C{j};t=q.spectrum;label=char(labels(j));
        for k=1:1+(idx>2)
            ax=nexttile(lay);hold(ax,'on');sty(ax);
            if idx<=2
                a=[q.theory q.T(:,1:2)];
                if idx==1
                    y=20*log10(abs(a));ylabel(ax,'幅度  (dB)');
                    unit='dB';r=q.metrics.RMSE_dB(2);
                else
                    y=unwrap(angle(a),[],1)*180/pi;
                    y=y-360*round((y(1,:)-y(1,1))/360);
                    ylabel(ax,'相位  (°)');unit='°';r=q.metrics.RMSE_deg(2);
                end
                h1=plot(ax,t.GHz,y(:,1),'-','Color',ink,'LineWidth',2.5);
                h2=plot(ax,t.GHz,y(:,2),'--','Color',teal,'LineWidth',1.6);
                h3=plot(ax,t.GHz,y(:,3),'o','Color',orange,'MarkerFaceColor','w','LineWidth',1.25,'MarkerSize',4.2);
                title(ax,sprintf('%s     /     三维 RMSE  %.4f %s',label,r,unit),'Interpreter','none');
                lim=[min(y,[],'all') max(y,[],'all')];ylim(ax,lim+[-1 1]*max(diff(lim),1e-5)*.085);
                if j==1
                    leg=legend(ax,[h1 h2 h3],{'TM 理论','二维 Ey','三维 Ex'},'Orientation','horizontal','Box','off');
                    leg.Layout.Tile='south';
                end
            else
                yline(ax,0,':','Color',slate,'HandleVisibility','off');
                if idx==3
                    if k==1,y=[t.D2_minus_TM_dB t.D3_minus_TM_dB];else,y=[t.D2_minus_TM_deg t.D3_minus_TM_deg];end
                    p=plot(ax,t.GHz,y(:,1),'--','Color',teal,'LineWidth',1.45);
                    r=plot(ax,t.GHz,y(:,2),'-o','Color',orange,'LineWidth',1.3,'MarkerSize',3.3);
                    if j==1 && k==1
                        leg=legend(ax,[p r],{'二维 − TM 理论','三维 − TM 理论'},'Orientation','horizontal','Box','off');
                        leg.Layout.Tile='south';
                    end
                else
                    u=q.extra;
                    if k==1,y=u.D3_window_dB;else,y=u.D3_window_deg;end
                    plot(ax,u.GHz,y,'-','Color',ink,'LineWidth',1.4);
                    plot(ax,u.GHz(1),y(1),'o','Color',orange,'MarkerFaceColor',orange);
                    set(ax,'XScale','log');xlim(ax,[.04 120]);xticks(ax,[.05 .1 .2 .5 1 2 5 10 20 50 110]);
                    xticklabels(ax,{'0.05','0.1','0.2','0.5','1','2','5','10','20','50','110'});
                end
                if k==1,ylabel(ax,'幅度差  (dB)');else,ylabel(ax,'相位差  (°)');end
                if idx==3,rng=1.10*max([1e-5;abs(y(:))]);ylim(ax,[-rng rng]);end
                title(ax,label,'Interpreter','none');
            end
            if idx~=4,xlim(ax,[0 110]);xticks(ax,0:10:110);end
            if (idx>2 && j==n) || (idx<=2 && j>n-nc),xlabel(ax,'频率  (GHz)');end
        end
    end
    dump(fig,files{idx});
end
    function f=create(w,h)
        f=figure('Visible','off','Color','w','Position',[30 30 w h],'PaperPositionMode','auto',...
            'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',11,'DefaultTextInterpreter','tex');
    end
    function sty(ax)
        grid(ax,'on');box(ax,'off');set(ax,'XColor',ink,'YColor',ink,'TickDir','out','GridAlpha',.14);
    end
    function head(f,ttl,subttl)
        pos=f.Position;hgt=pos(4);
        annotation(f,'textbox',[.054 1-52/hgt .91 38/hgt],'String',ttl,'EdgeColor','none','FontName',font,'FontSize',18,...
            'FontWeight','bold','Color',ink,'Interpreter','none');
        annotation(f,'textbox',[.054 1-89/hgt .922 31/hgt],'String',subttl,'EdgeColor','none','FontName',font,'FontSize',11,...
            'Color',slate,'Interpreter','none');
    end
    function dump(f,file)
        print(f,fullfile(out,[file '.png']),'-dpng','-r115');savefig(f,fullfile(out,[file '.fig']));close(f);
    end
end
