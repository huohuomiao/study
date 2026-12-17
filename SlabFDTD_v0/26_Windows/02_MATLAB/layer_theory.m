function [T,Tgrid,checks]=layer_theory(file,f)
% Normalized fixed-location TM insertion coefficient, with Case001 constants.
% Tgrid is the theory for 150 grid cells. T uses refined quadrature for ramps.
P=read_profile(file);f=f(:);
assert(all(isfinite(f) & f>0));
Tgrid=matrix_tm(f,P);
sameNu=all(P.nu==P.nu(1));
origDiff=NaN;
if sameNu
    % Use the unmodified historical MATLAB code with equal-thickness layers.
    if ~P.hasRamp && all(P.rows(:,1)==P.rows(1,1))
        ne=P.rows(:,2);
    else
        ne=P.ne;
    end
    legacy=legacy_tm(f,ne,P.nu(1));
    origDiff=max(abs(legacy-Tgrid));
    assert(origDiff<1e-7,'TM reference inconsistent with the original implementation');
    Tgrid=legacy;
end
T=Tgrid;
sizes=150;am=0;ph=0;
if P.hasRamp
    sizes=[150;600;1200;2400;4800];am=zeros(size(sizes));ph=am;
    for j=2:numel(sizes)
        next=matrix_tm(f,read_profile(file,sizes(j)/150));
        am(j)=max(abs(20*log10(abs(next./T))));
        ph(j)=max(abs(angle(next./T)*180/pi));
        T=next;
    end
end
checks=table(sizes,am,ph,repmat(origDiff,numel(sizes),1), ...
    'VariableNames',{'slices','max_change_dB','max_change_deg','max_original_150_abs_diff'});
assert(all(isfinite(T) & abs(T)>0) && all(isfinite(Tgrid) & abs(Tgrid)>0),'Invalid transmission');
end

function T=matrix_tm(f,P)
% Relative TM impedance, normalized to oblique incidence in vacuum.
% Common exponential factored out of sin/cos for strongly attenuating layers.
eps0=8.854187818e-12;k0=2*pi*f*sqrt(eps0*4*pi*1e-7);
s=sind(45);co=cosd(45);d=P.d;
A=ones(size(f));B=zeros(size(f));C=B;D=A;shift=B;loss=B;
for i=1:numel(P.ne)
    fp2=P.ne(i)*(1.6e-19)^2/(eps0*9.11e-31*(2*pi)^2);
    er=1-fp2./(f.*(f-1i*P.nu(i)));
    q=sqrt(er-s^2);
    Z=q./(co*er);
    a=k0.*q*d;h=-imag(a);
    u=exp(1i*real(a));v=exp(-1i*real(a)-2*h);
    ca=(u+v)/2;sa=(u-v)/2;
    E=A.*ca+B.*(sa./Z);F=A.*(sa.*Z)+B.*ca;
    G=C.*ca+D.*(sa./Z);H=C.*(sa.*Z)+D.*ca;
    A=E;B=F;C=G;D=H;
    loss=loss+h;
    shift=shift+d*s./real(q);
end
L=d*numel(P.ne);
% Use the very small mismatch in light-speed constants of the E03 correction.
phase=k0*co*L+(2*pi*f/299792458-k0)*s.*(shift-L*s/co);
T=2*exp(1i*phase-loss)./(A+B+C+D);
end

function T=legacy_tm(f,ne,nu)
n=numel(ne);d=0.006813465/n;
T=complex(zeros(size(f)));
eps0=8.854187818e-12;
fp2=ne*(1.6e-19)^2/(eps0*9.11e-31*(2*pi)^2);
for j=1:numel(f)
    ff=f(j);
    [~,p]=transmission_fuction_test(ff,ne,nu,d,45,n);
    [~,v]=transmission_fuction_test(ff,zeros(n,1),nu,d,45,n);
    er=1-fp2/(ff^2+nu^2)-1i*fp2*nu/(ff*(ff^2+nu^2));
    s=sind(45);q=sqrt(er-s^2);
    offset=sum(d*s./real(q))-d*n*tand(45);
    T(j)=(p/v)*exp(1i*2*pi*ff*s/299792458*offset);
end
end
