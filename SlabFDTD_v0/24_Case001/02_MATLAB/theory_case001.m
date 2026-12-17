function [T, Traw] = theory_case001(fHz,peak,nuHz)
% Historical fixed-point TM insertion coefficient (E03 reference convention).
% The original transmission_fuction_test takes Hz and equal layer thickness.
assert(all(isfinite(fHz) & fHz > 0,'all') && isscalar(peak) && peak>=0 && isscalar(nuHz) && nuHz>0);
theta=45;
ne=peak*[1;.1;.01];        % low z -> high z, E03 convention
d=0.006813465/3;           % nominal historical value; N*dz differs by 45 pm
T=complex(zeros(size(fHz))); Traw=T;
for n=1:numel(fHz)
    f=fHz(n);
    [~,p]=transmission_fuction_test(f,ne,nuHz,d,theta,3);
    [~,v]=transmission_fuction_test(f,zeros(3,1),nuHz,d,theta,3);
    kt=2*pi*f/299792458*sind(theta);
    Traw(n)=p;
    T(n)=p*exp(1i*kt*ray_shift(f,ne,nuHz,d,theta))/(v*exp(1i*kt*ray_shift(f,zeros(3,1),nuHz,d,theta)));
end
assert(all(isfinite(T),'all'),'Non-finite multilayer transfer');
end

% E03 analyze_3d_layered_transmission.m, lines 422-447
function lateral_shift = ray_shift(f, electron_density, collision_frequency_hz, layer_thickness_m, incident_angle_deg)
eps0 = 8.854187818e-12;
mu0 = 4 * pi * 1e-7;
electron_charge = 1.6e-19;
electron_mass = 9.11e-31;
k0 = 2 * pi * f * sqrt(eps0 * mu0);
lateral_shift = 0;

for layer_index = 1:numel(electron_density)
    plasma_frequency_hz = sqrt( ...
        electron_density(layer_index) * electron_charge^2 / ...
        (eps0 * electron_mass)) / (2 * pi);
    relative_permittivity = 1 ...
        - plasma_frequency_hz^2 / (f^2 + collision_frequency_hz^2) ...
        - 1i * plasma_frequency_hz^2 * collision_frequency_hz / ...
        (f * (f^2 + collision_frequency_hz^2));
    medium_wavenumber = k0 * sqrt(relative_permittivity);
    longitudinal_wavenumber = medium_wavenumber * sqrt( ...
        1 - (sind(incident_angle_deg) * k0 / medium_wavenumber)^2);
    propagation_constant = abs(real(longitudinal_wavenumber));
    transmitted_angle = asin( ...
        k0 * sind(incident_angle_deg) / ...
        sqrt((k0 * sind(incident_angle_deg))^2 + propagation_constant^2));
    lateral_shift = lateral_shift + layer_thickness_m * tan(transmitted_angle);
end
end
