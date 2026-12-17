function model_case001(name)
% Plot actual one-based sample positions. Ex and Ey have a half-cell
% horizontal offset. The display uses index units to match the solver logs.
if nargin==0, name='Case001_100k'; end
assert(~isempty(regexp(name,'^[A-Za-z0-9_-]+$','once')));
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'05_Results',name);
out=fullfile(folder,'model'); if ~isfolder(out),mkdir(out);end
f0=fullfile(folder,'plasma','Rcs'); g=readgeo(fullfile(f0,'geometry.txt'));
yt=readtable(fullfile(f0,'yee_z.csv')); ex=yt(strcmp(yt.component,'ex'),:);
ez=yt(strcmp(yt.component,'ez'),:); ey=yt(strcmp(yt.component,'ey'),:);
assert(isequal(ex.ne_m3,ey.ne_m3) && g.Z0==-79 && g.i0==16 && g.ia==315);
assert(isequal(ex.k_1based(ex.marker==4),(92:242)') && isequal(ez.k_1based(ez.marker==4),(91:241)'));
k2=(1:g.d2_nz+1)';
n2=g.d2_Ne0*((k2>=171 & k2<=220)+.1*(k2>=221 & k2<=270)+.01*(k2>=271 & k2<=321));
n2z=n2;n2z(k2>=321)=0;
n3=zeros(size(n2));n3z=n3;
n3(ex.k_1based-g.Z0)=ex.ne_m3;n3z(ez.k_1based-g.Z0)=ez.ne_m3;
assert(max(abs(n2-n3))/g.d2_Ne0<1e-12);
T=table(k2,k2+g.Z0,n2,n3,n2z,n3z,'VariableNames',{'k2','k3_mapped','D2_Ey_Ne','D3_Ex_Ne','D2_Ez_Ne','D3_Ez_Ne'});
T=T(T.k3_mapped>=1 & T.k3_mapped<=334,:);
writetable(T,fullfile(out,'aligned_profile.csv'));
writetable(T(abs(T.D2_Ez_Ne-T.D3_Ez_Ne)>g.d2_Ne0*1e-12,:),fullfile(out,'Ez_difference.csv'));
mm=g.dl*1e3;
layers=(1:3)';d=[g.d2_Ne0;g.d2_Ne0*.1;g.d2_Ne0*.01];
L=table(layers,d,repmat(g.d2_v/(2*pi),3,1),[171;221;271],[220;270;321],[92;142;192],[141;191;242],[91;142;192],[141;191;241],...
 'VariableNames',{'layer_by_ascending_z','Ne_per_m3','collision_Hz','k2_Ey_first','k2_Ey_last','k3_Ex_first','k3_Ex_last','k3_Ez_first','k3_Ez_last'});
writetable(L,fullfile(out,'layers.csv'));
probes=table(["A";"B"],[292;42],[371;121],[20;14],[7;6],[231;231],repmat(g.X0-166.5+.5,2,1),[50;50]*mm,...
    'VariableNames',{'probe','k3','k2','Ex_col','Ey_col','j_recorded','j_projected','gap_to_nearest_Ex_endpoint_mm'});
writetable(probes,fullfile(out,'probes.csv'));
col=[.075 .28 .49;.055 .54 .61;.60 .86 .85];navy=[.07 .15 .25];muted=[.27 .35 .46];red=[.83 .23 .07];
font='Microsoft YaHei'; fig=figure('Visible','off','Color','white','Position',[60 60 1270 790],...
    'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',11,'PaperPositionMode','auto');
boxtext([.043 .914 .92 .065],'三层平板与探针位置    /    45° 斜入射，TM',19,navy,'bold');
boxtext([.044 .852 .93 .064],sprintf('Δ = %.5f mm     ·     厚度 %.6f mm     ·     碰撞频率 %.3g GHz     ·     橙色虚线为 TF/SF 注入面，灰边为吸收层',mm,150*mm,g.d2_v/2/pi/1e9),11.5,muted,'normal');
for pane=1:2
    a=axes(fig,'Position',[.08+(pane-1)*.485 .211 .377 .56]);hold(a,'on');
    if pane==1
        width=g.d2_ny; height=g.d2_nz+1; pml=10; xl=20.5;xr=440.5;
        kz=[171 221 271 322]; ka=371; kb=121; xp=231;
        tx=[g.d2_left g.d2_left g.d2_right g.d2_right];
        tz=[1 g.d2_top g.d2_top 1];
        label1='二维辅助面    /    Ey'; labelx='j   （u 方向）';
    else
        width=g.ie_tot;height=g.ie_tot+1;pml=g.upml;xl=15.5;xr=316.5;
        kz=[92 142 192 243];ka=292;kb=42;xp=167;
        tx=[g.i0 g.i0 g.ia g.ia g.i0]+.5;
        tz=[g.k0 g.kc g.kc g.k0 g.k0]+1;
        label1='三维中心切面    /    Ex，j = 167';labelx='i   （x 方向）';
    end
    rectangle(a,'Position',[.5 .5 width height],'FaceColor',[.77 .81 .86],'EdgeColor','none');
    rectangle(a,'Position',[.5+pml .5+pml width-2*pml height-2*pml],'FaceColor',[.97 .98 .99],'EdgeColor','none');
    for m=1:3
        rectangle(a,'Position',[xl,kz(m)-.5,xr-xl,kz(m+1)-kz(m)],'FaceColor',col(m,:),'EdgeColor','none');
        textcolor=[1 1 1]; if m==3,textcolor=navy;end
        text(a,xp,(kz(m)+kz(m+1)-1)*.5,sprintf('%.3g × 10^{%d} m^{-3}',d(m)/10^floor(log10(d(m))),floor(log10(d(m)))),...
           'Color',textcolor,'FontSize',12,'FontWeight','bold','HorizontalAlignment','center');
    end
    plot(a,tx,tz,'--','Color',red,'LineWidth',1.7);
    plot(a,xp*[1 1],[ka kb],'o','MarkerFaceColor',red,'MarkerEdgeColor','w','LineWidth',1.4,'MarkerSize',10);
    text(a,xp+.034*width,ka,sprintf('A    k = %d',ka),'Color',navy,'FontSize',12,'FontWeight','bold');
    text(a,xp+.034*width,kb,sprintf('B    k = %d',kb),'Color',navy,'FontSize',12,'FontWeight','bold');
    text(a,.24*width,ka,'入射侧','HorizontalAlignment','center','Color',muted,'FontSize',11);
    text(a,.24*width,kb,'透射侧','HorizontalAlignment','center','Color',muted,'FontSize',11);
    xlim(a,[.5 width+.5]);ylim(a,[.5 height+.5]);xlabel(a,labelx);ylabel(a,'k   （z 方向）');
    xticks(a,[1 xp width]);yticks(a,[1 kb kz(1:3) kz(4)-1 ka height]);
    set(a,'Box','off','TickDir','out','LineWidth',1,'XColor',navy,'YColor',navy,'Layer','top');
    title(a,label1,'FontSize',14,'FontWeight','bold','Color',navy);
end
boxtext([.044 .061 .94 .043],'波从高 k 向低 k 传播。A 记录入射与反射的叠加场，B 的有介质场除以同点真空场得到复透射系数。',11,navy,'normal');
boxtext([.044 .019 .94 .043],'图中使用一基下标。两图各自显示完整区域，坐标比例不同。二维原探针 j = 231，三维 Ex 反投影对应 j = 229.5。',10.5,muted,'normal');
print(fig,fullfile(out,'model_grid.png'),'-dpng','-r122');savefig(fig,fullfile(out,'model_grid.fig'));close(fig);
    function boxtext(loc,txt,sz,c,w)
        annotation(fig,'textbox',loc,'String',txt,'FontSize',sz,'Color',c,'FontName',font,'Interpreter','none','FontWeight',w,'VerticalAlignment','middle','EdgeColor','none');
    end
end
function g=readgeo(file)
fid=fopen(file);assert(fid>=0);a=textscan(fid,'%s%f');fclose(fid);g=cell2struct(num2cell(a{2}),a{1},1);
end
