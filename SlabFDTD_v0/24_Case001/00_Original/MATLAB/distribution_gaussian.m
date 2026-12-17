function [Nef]=distribution_gaussian(L,D,N,Ne_max,gauss_var1,gauss_var2)
    Lmid=0.5;
    for i=1:N
        if (D*(i-1))<(L*Lmid)
             Nef(i)=Ne_max*exp(-gauss_var1*(D*(i-1)-L*Lmid).^2);             %gauss_var1=1000 
        else
             Nef(i)=Ne_max*exp(-gauss_var2*(D*(i-1)-L*Lmid).^2);        %gauss_var2=500
        end
    end

end