function time_figures(R,dest)
% Regenerate the editable figures from all_windows.mat without rerunning CUDA.
assert(isequal(R.keys,["uniform" "three" "ten" "continuous"]));
font='Microsoft YaHei';ink=[.08 .18 .29];slate=[.31 .41 .52];
linecolors=[.82 .31 .10;.06 .49 .50;.13 .29 .57];
labels=["均匀" "三层" "十层" "连续"];
titles=["二维","三维"];
stepText=compose('%g 万步',R.N/1e4);
nbin=R.summary.bins(1);ff=R.summary.first_GHz(1);last=R.summary.last_GHz(1);
note=sprintf('同一组 %d 个频点     %.3f – %.3f GHz     |     45°  TM     |     真空与介质均从第 1 步截取',nbin,ff,last);
if strcmp(R.name,'replay'),note=['旧记录软件回放   /   ' note];end
bar_grid(R.summary,'rmse','二维、三维与理论的均方根误差',note);
bar_grid(R.dense,'rmse_dense','固定 50 MHz 取样下的均方根误差','0.05 – 110 GHz     |     每个窗口 2200 点     |     补零取样，频率分辨率由原始时长决定');
fields=["_minus_TM_dB","_minus_TM_deg"];
units=["幅度误差  (dB)","相位误差  (°)"];
fnames=["error_dB","error_deg"];
for k=1:2
    [fig,lay]=build(1350,1080,4,2,"逐频对照    /    "+units(k),note);
    for i=1:4
        a=R.cases{i}.common;
        col=["D2"+fields(k),"D3"+fields(k)];
        yy=a{:,col};
        limits=[min([0;yy(:)]) max([0;yy(:)])];limits=limits+[-1 1]*diff(limits)*.115;
        for d=1:2
            ax=nexttile(lay);style(ax);
            yline(ax,0,':','Color',slate,'HandleVisibility','off');
            sty={'--o','-s','-'};
            hp=gobjects(3,1);
            for n=1:3
                mask=a.steps==R.N(n);
                hp(n)=plot(ax,a.GHz(mask),yy(mask,d),sty{n},'Color',linecolors(n,:),'MarkerSize',3.4,...
                    'LineWidth',1.1+.16*n);
            end
            title(ax,labels(i)+"    /    "+titles(d));
            ylim(ax,limits);xlim(ax,[0 110]);xticks(ax,0:10:110);
            if d==1,ylabel(ax,units(k));end
            if i==4,xlabel(ax,'频率  (GHz)');end
            if i==1 && d==1,leg(ax,hp,stepText);end
        end
    end
    writeout(fig,fnames(k));
end
[fig,lay]=build(1350,845,2,2,stepText(3)+"透射幅度    /    TM 理论与 FDTD", ...
     '连续曲线为 MATLAB 理论。仿真只标记最长时窗的原生频点，二维和三维使用同位置真空作参考。');
for i=1:4
    ax=nexttile(lay);style(ax);
    a=R.cases{i}.native;b=R.cases{i}.dense;
    a=a(a.steps==R.N(3) & logical(a.valid),:);b=b(b.steps==R.N(3),:);
    p1=plot(ax,b.GHz,b.TM_dB,'-','LineWidth',2.2,'Color',ink);
    p2=plot(ax,a.GHz,a.D2_dB,'o','MarkerSize',4.8,'Color',linecolors(2,:));
    p3=plot(ax,a.GHz,a.D3_dB,'.','MarkerSize',7.3,'Color',linecolors(1,:));
    title(ax,labels(i));ylabel(ax,'透射幅度  (dB)');
    xlim(ax,[0 110]);xticks(ax,0:10:110);
    if i>2,xlabel(ax,'频率  (GHz)');end
    if i==1,leg(ax,[p1 p2 p3],{'TM 理论','二维','三维'});end
end
writeout(fig,'transmission_last');

    function bar_grid(tab,file,caption,detail)
        [f,l]=build(1550,850,2,2,caption,detail);
        fieldsBar=["RMSE_dB","RMSE_deg"];
        tag=["幅度 RMSE  (dB)","相位 RMSE  (°)"];
        vals=zeros(4,3,2,2);
        for dim=1:2
            for u=1:4
                z=tab(tab.model==R.keys(u) & tab.comparison=="D"+(dim+1)+"-TM",:);
                assert(isequal(z.steps,R.N'));
                for comp=1:2
                    vals(u,:,dim,comp)=z.(fieldsBar(comp))';
                end
            end
        end
        for comp=1:2
            ceiling=max(vals(:,:,:,comp),[],'all')*1.20;
            for dim=1:2
                ax=nexttile(l);style(ax);ax.XGrid='off';
                val=vals(:,:,dim,comp);
                g=bar(ax,1:4,val,.85,'grouped','EdgeColor','none');
                for v=1:3
                    g(v).FaceColor=linecolors(v,:);
                    text(ax,g(v).XEndPoints+(v-2)*.052,g(v).YEndPoints+.018*ceiling,compose('%.3f',val(:,v)),...
                        'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',9,'Color',ink,'FontName','Arial');
                end
                xlim(ax,[.45 4.55]);xticks(ax,1:4);xticklabels(ax,labels);
                ylim(ax,[0 ceiling]);ylabel(ax,tag(comp));title(ax,titles(dim)+"    /    "+tag(comp));
                if comp==1 && dim==1,leg(ax,g,stepText);end
            end
        end
        writeout(f,file);
    end
    function [f,l]=build(w,h,nrow,ncol,header,sub)
        f=figure('Visible','off','Color','w','Position',[15 15 w h],'PaperPositionMode','auto',...
            'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',11,'DefaultTextInterpreter','none');
        annotation(f,'textbox',[.045 1-49/h .925 39/h],'String',header,'EdgeColor','none','FontName',font,...
            'FontSize',18,'FontWeight','bold','Color',ink,'Interpreter','none');
        annotation(f,'textbox',[.045 1-84/h .93 30/h],'String',sub,'EdgeColor','none','FontName',font,...
            'FontSize',11,'Color',slate,'Interpreter','none');
        l=tiledlayout(f,nrow,ncol,'TileSpacing','compact','Padding','loose');
        l.OuterPosition=[.016 0 .97 1-90/h];
    end
    function style(a)
        hold(a,'on');grid(a,'on');box(a,'off');
        set(a,'XColor',ink,'YColor',ink,'TickDir','out','GridAlpha',.15);
    end
    function leg(a,handles,txt)
        lg=legend(a,handles,txt,'Box','off','Orientation','horizontal','FontName',font);
        lg.Layout.Tile='south';
    end
    function writeout(f,file)
        print(f,fullfile(dest,string(file)+".png"),'-dpng','-r112');
        savefig(f,fullfile(dest,string(file)+".fig"));close(f);
    end
end
