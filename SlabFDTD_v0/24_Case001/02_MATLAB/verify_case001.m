function verify_case001(name, useAligned)
% Independent checks of all historical channels and the auxiliary-only replay.
arguments
    name (1,:) char = 'Case001_100k'
    useAligned (1,1) logical = true
end
assert(~isempty(regexp(name,'^[A-Za-z0-9_-]+$','once')));
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'05_Results',name); out=fullfile(folder,'analysis');
s=load(fullfile(out,'spectrum.mat'),'dt','N','peak','nuHz','valid','T0','T2','T3','f');
assert(s.peak==3e19 && s.nuHz==2e9 && s.N==100000,'E03 comparison requires the nominal 100k case');
tags={'plasma','vacuum'};oldname={'probe_data等离子体(1).txt','probe_data 无等离子体.txt'};
sig=zeros(s.N,4,2); summaries=cell(1,2);
for j=1:2
    ff=fullfile(folder,tags{j},'Rcs','probe_data.txt');
    old=fullfile(root,'00_Original','MATLAB',oldname{j});
    fid=fopen(ff,'r');assert(fid>=0);for a=1:5, header=fgetl(fid);end;fclose(fid);
    fields=strsplit(strtrim(header));
    fid=fopen(old,'r');assert(fid>=0);for a=1:5, header=fgetl(fid);end;fclose(fid);
    assert(isequal(fields,strsplit(strtrim(header))),'Column conventions changed');
    new=readmatrix(ff,'FileType','text','NumHeaderLines',5);
    archive=readmatrix(old,'FileType','text','NumHeaderLines',5);
    assert(isequal(size(new),[s.N,41]) && isequal(size(new),size(archive)) && isequal(new(:,1),archive(:,1)));
    err=new(:,2:end)-archive(:,2:end); ref=vecnorm(archive(:,2:end),2,1); ref(ref==0)=NaN;
    [peaks,indices]=max(abs(new(:,2:end)),[],1);
    [oldPeaks,oldIndices]=max(abs(archive(:,2:end)),[],1);
    summaries{j}=table(repmat(string(tags{j}),40,1),(2:41)',string(fields(2:end))',peaks',indices',oldPeaks',oldIndices',...
        max(abs(err),[],1)',(vecnorm(err,2,1)./ref)',...
        'VariableNames',{'scene','column','field','peak_abs','peak_step','E03_peak_abs','E03_peak_step','max_abs_diff','relative_L2'});
    if useAligned
        A=readmatrix(fullfile(folder,'coord_check',tags{j},'Rcs','aligned.csv'),'NumHeaderLines',1);
        assert(isequal(size(A),[s.N,9]) && isequal(A(:,1),new(:,1)) && all(isfinite(A),'all'));
        a0=max(abs(new(:,[6 7])-A(:,[2 6])),[],'all');
        a1=max(abs(A(:,[5 9])+.5*(A(:,[3 7])+A(:,[4 8]))),[],'all');
        fprintf('%s replay-vs-CUDA max = %.6g, projected-vs-interpolated max = %.6g\n',tags{j},a0,a1);
        assert(a0<1e-11 && a1<1e-11,'D2 replay must match native probe and Yee interpolation');
        sig(:,: ,j)=[-new(:,6),A(:,5),new(:,14),new(:,20)];
        Y=[-new(:,6) A(:,5) -new(:,7) A(:,9)]; actual=new(:,[14 14 20 20]);
        record{j}=table(repmat(string(tags{j}),4,1),["B";"B";"A";"A"],[231;229.5;231;229.5],...
            (vecnorm(actual-Y,2,1)./vecnorm(Y,2,1))',max(abs(actual-Y),[],1)',repmat(a0,4,1),repmat(a1,4,1),...
            'VariableNames',{'scene','probe','j2','relative_L2_against_D2','max_abs_diff','repeat_max_abs','interpolation_max_abs'}); %#ok<AGROW>
    end
end
compare=vertcat(summaries{:});
writetable(compare,fullfile(out,'historical_traces.csv'));
disp(compare(ismember(compare.column,[6 7 14 20]),:));
if ~useAligned, return;end
checks=vertcat(record{:});writetable(checks,fullfile(out,'coordinate_check.csv'));disp(checks);
X=fft(sig-mean(sig,1),[],1);
ix=round(s.f*s.dt*s.N)+1;
T=X(ix,:,1)./X(ix,:,2);
assert(max(abs(T(:,1)-s.T2))<1e-10 && max(abs(T(:,3)-s.T3))<1e-10);
dB=@(x)20*log10(abs(x)); deg=@(x)angle(x)*180/pi;
diffs=[T(:,1)./s.T0 T(:,2)./s.T0 s.T3./T(:,1) s.T3./T(:,2) T(:,2)./T(:,1)];
checkSpectrum=table(s.f/1e9,s.valid,dB(T(:,1)),dB(T(:,2)),deg(T(:,1)),deg(T(:,2)),dB(diffs(:,5)),deg(diffs(:,5)),...
   'VariableNames',{'GHz','source_valid','j231_dB','j229p5_dB','j231_deg','j229p5_deg','shift_dB','shift_deg'});
writetable(checkSpectrum,fullfile(out,'coordinate_spectrum.csv'));
Q=table(["2D j231 vs TM";"2D j229.5 vs TM";"3D vs 2D j231";"3D vs 2D j229.5";"2D j229.5 vs j231"],...
    sqrt(mean(dB(diffs(s.valid,:)).^2,1))',sqrt(mean(deg(diffs(s.valid,:)).^2,1))',...
    'VariableNames',{'pair','amplitude_RMSE_dB','phase_RMSE_deg'});
writetable(Q,fullfile(out,'coordinate_metrics.csv'));disp(Q);
fig=figure('Visible','off','Position',[50 50 1200 770],'Color','w','DefaultTextFontName','Microsoft YaHei','DefaultAxesFontName','Microsoft YaHei',...
    'DefaultAxesFontSize',11,'PaperPositionMode','auto');
labels={'等离子体','真空'}; cols=[.05 .23 .35; .89 .35 .09;0 .51 .46];
t=(0:s.N-1)'*s.dt*1e12;
for j=1:2
    [~,p]=max(abs(sig(:,3,j))); use=abs(t-t(p))<=12;
    subplot(2,2,j);hold on
    plot(t(use),sig(use,3,j),'Color',cols(1,:),'LineWidth',2.4);
    plot(t(use),sig(use,1,j),'--','Color',cols(2,:),'LineWidth',1.4);
    plot(t(use),sig(use,2,j),':','Color',cols(3,:),'LineWidth',1.8);
    title([labels{j} '    /    B 点主脉冲']);ylabel('Ex  (V/m)');xlabel('时间  (ps)');grid on;box off
    region={'northwest','southwest'};
    yy=sig(use,1:3,j); yr=[min(yy,[],'all'),max(yy,[],'all')];
    ylim(yr+[-1 1]*diff(yr)*.08);
    legend({'三维','二维  j = 231','二维  j = 229.5'},'Location',region{j},'Box','off','FontSize',9.5);
    subplot(2,2,j+2);hold on
    plot(t(use),sig(use,3,j)-sig(use,1,j),'--','Color',cols(2,:),'LineWidth',1.6);
    plot(t(use),sig(use,3,j)-sig(use,2,j),'Color',cols(3,:),'LineWidth',1.6);
    title('同时间层的三维场减二维投影场');xlabel('时间  (ps)');ylabel('差值  (V/m)');grid on;box off
    legend({'原记录点','投影坐标'},'Location','best','Box','off');
end
sgtitle('二维取样坐标对照    /    全部波形使用原始幅值和时间轴','FontName','Microsoft YaHei','FontSize',16,'FontWeight','bold');
print(fig,fullfile(out,'coordinate_check.png'),'-dpng','-r118');savefig(fig,fullfile(out,'coordinate_check.fig'));close(fig);
end
