#pragma once
#include <sstream>
// Nominal physical slab occupies 150 equal Yee cell intervals, low z first.
// CSV endpoints are values on the low/high-z faces of each segment.
// Ne(s) = Ne_high + (Ne_low-Ne_high)*(1-s)^power, 0<=s<=1.
// Exact cell averages preserve the column density for ramps and power laws.
struct Profile {
    static constexpr int width = 150;
    double ne[width]{}, hz[width]{}, max_ne=0;
    int row[width]{}, segments=0;
    bool load(const char* path, bool vacuum) {
        std::ifstream fin(path);
        std::string line;
        if(!std::getline(fin,line)) return false;
        if(line.compare(0,3,"\xEF\xBB\xBF")==0) line.erase(0,3);
        if(line!="cells,Ne_low_m3,Ne_high_m3,power,nu_Hz") return false;
        int next=0;
        while(std::getline(fin,line)) {
            if(line.find_first_not_of(" \t\r")==std::string::npos) continue;
            std::istringstream ss(line);
            int n;
            char sep[4], garbage;
            double lo,hi,p,nu;
            if(!(ss>>n>>sep[0]>>lo>>sep[1]>>hi>>sep[2]>>p>>sep[3]>>nu)
                || (ss>>garbage)) return false;
            for(char v:sep) if(v!=',')return false;
            if(n<1 || n>width-next || !(lo>0 && lo<=1e22 && hi>0 && hi<=1e22 &&
                 p>0 && p<=100 && nu>=1e6 && nu<=1e13)) return false;
            ++segments;
            for(int j=0; j<n; ++j,++next) {
                double a=double(n-j)/n, b=double(n-j-1)/n;
                const double w=lo==hi ? 0.0 : n*(std::pow(a,p+1)-std::pow(b,p+1))/(p+1);
                const double val=hi+(lo-hi)*w;
                if(!std::isfinite(val) || val<=0) return false;
                ne[next]=vacuum?0:val;
                hz[next]=nu;
                if(ne[next]>max_ne)max_ne=ne[next];
                row[next]=segments;
            }
        }
        return next==width && !fin.bad();
    }
    // Case001 compatibility: tangential field has 151 samples. The normal
    // component historically extends by one sample at the low-z interface.
    static int bounded(int i){return i<0 ? 0 : (i>=width?width-1:i);}
    static int at_material_z(int kz){return bounded((kz-151)/2);}
    static int at_d2_z(int k1){return bounded(k1-171);}
};
