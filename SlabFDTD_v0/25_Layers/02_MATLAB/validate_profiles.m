function validate_profiles
% Tests of the four distributed profiles before new experiments.
root=fileparts(fileparts(mfilename('fullpath')));
f=[(1:52)'*2.112;.05;.1;.2;.5;(1:110)']*1e9;
old=readtable(fullfile(root,'00_Baseline','transmission.csv'));
names=["uniform","three","ten","continuous","example_variable_nu"];
M=zeros(5,7);
for j=1:5
    nm=names(j);
    path=fullfile(root,'03_Models',nm+".csv");
    P=read_profile(path);
    [T,Tg,C]=layer_theory(path,f);
    if j<=4,assert(abs(P.meanNe/1.11e19-1)<1e-12);end
    if j==2
        de=max(abs(T(1:52)-(old.theory_re+1i*old.theory_im)));
        fprintf('Case001 three-layer transfer max abs change %.9g\n',de);assert(de<1e-9);
    elseif j==3
        CP=read_profile(fullfile(root,'03_Models','continuous.csv'));
        assert(max(abs(mean(reshape(CP.ne,15,10))'./P.rows(:,2)-1))<1e-13)
    end
    M(j,:)=[P.meanNe,min(P.ne),max(P.ne),max(abs(20*log10(abs(Tg./T)))),max(abs(angle(Tg./T)))*180/pi,C.max_change_dB(end),C.max_change_deg(end)];
    disp(nm);disp(C)
    assert(C.max_change_dB(end)<1e-3 && C.max_change_deg(end)<.01);
end
D=addvars(array2table(M,'VariableNames',{'mean_Ne','min_Ne','max_Ne','max_150_vs_ref_dB','max_150_vs_ref_deg','last_dB','last_deg'}),names','Before',1,'NewVariableNames','model');
disp(D)
writetable(D,fullfile(root,'06_Validation','theory_checks.csv'));
end
