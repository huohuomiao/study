function [TE,TM]=transmission_fuction_test(f,Ne,Ve,D,Theta,N)
    Qe=1.6*10^(-19);
    e0=8.854187818*10^(-12);
    u0=4*pi*10^(-7);
    me=9.11*10^(-31);
    K0=2*pi*f*(e0*u0)^0.5;
    Z0=(u0/e0)^0.5;
    j=(-1)^0.5;
    t=0;
    wp=zeros(N,1);
    fp=zeros(N,1);
    Er=zeros(N,1);
    K=zeros(N,1);
    Z=zeros(N,1);
    a=zeros(N,1);
    b=zeros(N,1);
    theta=zeros(N,1);
    theta_t=zeros(N,1);
    theta_cos=zeros(N,1);
    k=zeros(N,1);
    Zte=zeros(N,1);
    Ztm=zeros(N,1);
    ABCD_te=ones(2,2);
    ABCD_tm=ones(2,2);
        for i=1:N
            wp(i)=(Ne(i)*Qe^2/(e0*me))^0.5;     %等离子体特征角频率
            fp(i)=wp(i)/(2*pi);
            Er(i)=(1-fp(i)^2/(f^2+Ve^2)-j*fp(i)^2*Ve/(f*(f^2+Ve^2)));
        end
    for i=1:N

        %Er(i)=1;
        K(i)=K0*(Er(i))^0.5;
        Z(i)=Z0/(Er(i))^0.5;
        theta(i)=asin(sin(Theta*pi/180)*K0/K(i));
        theta_cos(i)=(1-(sin(Theta*pi/180)*K0/K(i))^2)^0.5;
        k(i)=K(i)*theta_cos(i);
        b(i)=abs(real(k(i)));
        a(i)=abs(imag(k(i)));
        k(i)=b(i)-j*a(i);
        
        theta_t(i)=asin(K0*sin(Theta*pi/180)/((K0*sin(Theta*pi/180))^2+b(i)^2)^0.5);
        
        Zte(i)=Z(i)*sec(theta(i));
        Ztm(i)=Z(i)*cos(theta(i));

        ABCDte=[cosh(j*k(i)*D),Zte(i)*sinh(j*k(i)*D);sinh(j*k(i)*D)/Zte(i),cosh(j*k(i)*D)];
        ABCDtm=[cosh(j*k(i)*D),Ztm(i)*sinh(j*k(i)*D);sinh(j*k(i)*D)/Ztm(i),cosh(j*k(i)*D)];
        if(i==1)
            ABCD_te=ABCDte;
            ABCD_tm=ABCDtm;
        else
            ABCD_te=ABCD_te*ABCDte;
            ABCD_tm=ABCD_tm*ABCDtm;
        end   
        t=t+D*tan(theta_t(i));
    end
    TE=2*exp(-j*K0*sin(Theta*pi/180)*t)/(ABCD_te(1,1)+ABCD_te(1,2)/(Z0*sec(Theta*pi/180))+(Z0*sec(Theta*pi/180))*(ABCD_te(2,1)+ABCD_te(2,2)/(Z0*sec(Theta*pi/180))));
    TM=2*exp(-j*K0*sin(Theta*pi/180)*t)/(ABCD_tm(1,1)+ABCD_tm(1,2)/(Z0*cos(Theta*pi/180))+(Z0*cos(Theta*pi/180))*(ABCD_tm(2,1)+ABCD_tm(2,2)/(Z0*cos(Theta*pi/180))));


end

