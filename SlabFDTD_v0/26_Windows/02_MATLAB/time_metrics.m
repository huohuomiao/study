function [M,D,H]=time_metrics(A)
% RMSE relative to theory and changes between windows are separate quantities.
% Common and dense sample frequencies are identical in each prefix.
types=["common","native","dense"];
labels=["D2-TM","D3-TM","D3-D2"];
ranges=[.05 110;.05 10;10 30;30 60;60 90;90 110;30 110];
band=["all","lt10","10_30","30_60","60_90","90_110","ge30"];
u=cell(3*3*3*numel(band),1);v=cell(2*3*3*numel(band),1);h=cell(2*3*numel(band),1);
im=0;id=0;ih=0;
for grid=types
    raw=A.(grid);
    if grid=="native",raw=raw(logical(raw.valid),:);end
    for b=1:numel(band)
        keep=raw.GHz>=ranges(b,1) & (raw.GHz<ranges(b,2) | (ranges(b,2)==110 & raw.GHz<=110));
        w=raw(keep,:);
        if isempty(w),continue,end
        for k=1:3
            ca=cell(3,1);
            for j=1:3
                p=w(w.steps==A.N(j),:);
                if isempty(p),continue,end
                t=complex(p.TM_re,p.TM_im);
                d2=complex(p.D2_re,p.D2_im);
                d3=complex(p.D3_re,p.D3_im);
                if k==1,x=d2;y=t;elseif k==2,x=d3;y=t;else,x=d3;y=d2;end
                ratio=x./y;
                a=dbval(ratio);f=phaseval(ratio);
                [~,ma]=max(abs(a));[~,mp]=max(abs(f));
                im=im+1;
                u{im}={A.name,grid,band(b),labels(k),A.N(j),height(p),p.GHz(1),p.GHz(end), ...
                    rootmean(a),rootmean(f),rootmean(x-y),mean(a),p.GHz(ma),a(ma),p.GHz(mp),f(mp)};
                ca{j}=struct('g',p.GHz,'z',ratio,'a',a,'p',f,'x',x);
            end
            if grid=="native" || any(cellfun(@isempty,ca)),continue,end
            e=zeros(numel(ca{1}.g),3);q=e;
            for j=1:3
                assert(isequal(ca{1}.g,ca{j}.g));
                e(:,j)=abs(ca{j}.a);q(:,j)=abs(ca{j}.p);
            end
            ih=ih+1;
            h{ih}={A.name,grid,band(b),labels(k),size(e,1), ...
                sum(e(:,3)<e(:,1)),sum(all(diff(e,1,2)<0,2)),sum(all(diff(e,1,2)>0,2)), ...
                sum(q(:,3)<q(:,1)),sum(all(diff(q,1,2)<0,2)),sum(all(diff(q,1,2)>0,2)), ...
                100*(1-rootmean(e(:,3))/rootmean(e(:,1))),100*(1-rootmean(q(:,3))/rootmean(q(:,1)))};
            for ij=[1 2 1;2 3 3]
                i=ij(1);j=ij(2);
                dr=ca{j}.z./ca{i}.z;
                da=dbval(dr);dp=phaseval(dr);
                [~,ma]=max(abs(da));[~,mp]=max(abs(dp));
                id=id+1;
                v{id}={A.name,grid,band(b),labels(k),A.N(i),A.N(j),numel(da), ...
                    rootmean(da),rootmean(dp),ca{i}.g(ma),da(ma),ca{i}.g(mp),dp(mp), ...
                    rootmean(e(:,j))-rootmean(e(:,i)),rootmean(q(:,j))-rootmean(q(:,i)), ...
                    sum(e(:,j)<e(:,i)),sum(q(:,j)<q(:,i))};
            end
        end
    end
end
M=as_table(u,im,{'model','grid','band','comparison','steps','bins','first_GHz','last_GHz', ...
    'RMSE_dB','RMSE_deg','complex_RMSE','mean_dB','worst_amp_GHz','signed_worst_dB','worst_phase_GHz','signed_worst_deg'});
D=as_table(v,id,{'model','grid','band','comparison','from_steps','to_steps','bins','shift_RMS_dB','shift_RMS_deg', ...
    'peak_shift_amp_GHz','signed_peak_shift_dB','peak_shift_phase_GHz','signed_peak_shift_deg', ...
    'RMSE_delta_dB','RMSE_delta_deg','amp_improved','phase_improved'});
H=as_table(h,ih,{'model','grid','band','comparison','bins','amp_improved','amp_strictly_down','amp_strictly_up', ...
    'phase_improved','phase_strictly_down','phase_strictly_up','amp_RMSE_drop_pct','phase_RMSE_drop_pct'});
end

function t=as_table(x,n,headers)
t=cell2table(vertcat(x{1:n}),'VariableNames',headers);
for name=["model","grid","band","comparison"]
    t.(name)=string(t.(name));
end
end
function y=rootmean(x)
y=sqrt(mean(abs(x).^2));
end
function y=dbval(x)
y=20*log10(abs(x));
end
function y=phaseval(x)
y=angle(x)*180/pi;
end
