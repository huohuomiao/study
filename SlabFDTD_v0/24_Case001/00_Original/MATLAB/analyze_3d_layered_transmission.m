clear;
clc;
close all;

%% 0° 极化分层等离子体：二维/三维复透射系数与 TM 理论对比
% 数据列以文件中的表头为准（包含第 1 列 t）：
%   14: d3_before_ex   16: d3_before_ez
%   20: d3_after_ex    22: d3_after_ez
%
% 代码内部把 pol_deg=0 标为“纯 TE_x”，但 d2_fill_sftf_e_kernel 的
% 坐标投影关系为 global Ex=-d2_Ey、global Ez=d2_Ez。按理论函数采用的
% 入射面 TE/TM 定义，这两个分量必须和 TM（p 极化）比较。
% 第 14/15 列是同一点的 Ex/Ey 分量，不是层前/层后波形。
%
% 为消除源波形、探针至源的真空传播相位以及系统固定延迟，仿真复
% 透射系数使用同一空间点的等离子体/真空比：
%   T_sim = FFT(E_plasma,before) / FFT(E_vacuum,before)
% 理论曲线同样除以相同厚度的真空层结果，形成同参考面的插入系数。

workdir = fileparts(mfilename('fullpath'));
plasma_file = fullfile(workdir, 'probe_data等离子体(1).txt');
vacuum_file = fullfile(workdir, 'probe_data 无等离子体.txt');
theory_function_dir = workdir;
addpath(theory_function_dir);

assert(isfile(plasma_file), '找不到等离子体数据文件：%s', plasma_file);
assert(isfile(vacuum_file), '找不到真空数据文件：%s', vacuum_file);

fprintf('读取等离子体数据：%s\n', plasma_file);
plasma_data = readmatrix(plasma_file, 'FileType', 'text', 'NumHeaderLines', 5);
fprintf('读取真空数据：%s\n', vacuum_file);
vacuum_data = readmatrix(vacuum_file, 'FileType', 'text', 'NumHeaderLines', 5);

assert(size(plasma_data, 2) >= 41, '等离子体文件应至少包含 41 列，实际为 %d 列。', size(plasma_data, 2));
assert(size(vacuum_data, 2) >= 41, '真空文件应至少包含 41 列，实际为 %d 列。', size(vacuum_data, 2));
assert(size(plasma_data, 1) == size(vacuum_data, 1), '两份数据的采样点数不一致。');
assert(all(isfinite(plasma_data(:, [1, 4, 6, 14, 16, 20, 22])), 'all'), '等离子体关键列包含 NaN/Inf。');
assert(all(isfinite(vacuum_data(:, [1, 4, 6, 14, 16, 20, 22])), 'all'), '真空关键列包含 NaN/Inf。');

N = size(plasma_data, 1);
assert(all(plasma_data(:, 1) == vacuum_data(:, 1)), '两份数据的时间步编号不一致。');
assert(all(diff(plasma_data(:, 1)) == 1), '时间步编号不是连续递增整数。');

%% CUDA 内嵌二维探针与 MATLAB 保存波形逐样点核对
matlab_plasma_file = fullfile(workdir, 'plmsa.mat');
matlab_vacuum_file = fullfile(workdir, 'v.mat');
assert(isfile(matlab_plasma_file), '找不到 MATLAB 等离子体波形：%s', matlab_plasma_file);
assert(isfile(matlab_vacuum_file), '找不到 MATLAB 真空波形：%s', matlab_vacuum_file);
matlab_plasma = load(matlab_plasma_file);
matlab_vacuum = load(matlab_vacuum_file);

probe_names = ["a2aa1"; "a2aa2"; "a2aa3"; "a2aa4"; "a2ey1"; "a2ey2"];
probe_columns = (2:7).';
plasma_max_abs_diff = zeros(6, 1);
plasma_relative_l2 = zeros(6, 1);
vacuum_max_abs_diff = zeros(6, 1);
vacuum_relative_l2 = zeros(6, 1);
plasma_peak_sample_matlab = zeros(6, 1);
plasma_peak_sample_cuda2d = zeros(6, 1);
vacuum_peak_sample_matlab = zeros(6, 1);
vacuum_peak_sample_cuda2d = zeros(6, 1);

for probe_index = 1:6
    probe_name = char(probe_names(probe_index));
    assert(isfield(matlab_plasma, probe_name), 'plmsa.mat 缺少变量 %s。', probe_name);
    assert(isfield(matlab_vacuum, probe_name), 'v.mat 缺少变量 %s。', probe_name);
    matlab_plasma_wave = matlab_plasma.(probe_name)(:);
    matlab_vacuum_wave = matlab_vacuum.(probe_name)(:);
    cuda2d_plasma_wave = plasma_data(:, probe_columns(probe_index));
    cuda2d_vacuum_wave = vacuum_data(:, probe_columns(probe_index));
    assert(numel(matlab_plasma_wave) == N && numel(matlab_vacuum_wave) == N, ...
        'MATLAB 波形 %s 的长度与 TXT 不一致。', probe_name);

    plasma_difference = cuda2d_plasma_wave - matlab_plasma_wave;
    vacuum_difference = cuda2d_vacuum_wave - matlab_vacuum_wave;
    plasma_max_abs_diff(probe_index) = max(abs(plasma_difference));
    plasma_relative_l2(probe_index) = norm(plasma_difference) / max(norm(matlab_plasma_wave), eps);
    vacuum_max_abs_diff(probe_index) = max(abs(vacuum_difference));
    vacuum_relative_l2(probe_index) = norm(vacuum_difference) / max(norm(matlab_vacuum_wave), eps);
    [~, plasma_peak_sample_matlab(probe_index)] = max(abs(matlab_plasma_wave));
    [~, plasma_peak_sample_cuda2d(probe_index)] = max(abs(cuda2d_plasma_wave));
    [~, vacuum_peak_sample_matlab(probe_index)] = max(abs(matlab_vacuum_wave));
    [~, vacuum_peak_sample_cuda2d(probe_index)] = max(abs(cuda2d_vacuum_wave));
end

probe_parity_table = table( ...
    probe_names, probe_columns, ...
    plasma_max_abs_diff, plasma_relative_l2, ...
    vacuum_max_abs_diff, vacuum_relative_l2, ...
    plasma_peak_sample_matlab, plasma_peak_sample_cuda2d, ...
    vacuum_peak_sample_matlab, vacuum_peak_sample_cuda2d);

% 与当前 tset02.m 完全一致的时步参数。
fmax = 110e9;
WL = 60;
courant_factor = 0.3125;
dt = courant_factor / (fmax * WL * 10);

% 0° 极化的主分量。波从较大的 k 向较小的 k 传播：
% after(k=292) 位于入射侧，before(k=42) 位于透射侧。
p_before_ex = plasma_data(:, 14);
v_before_ex = vacuum_data(:, 14);
p_before_ez = plasma_data(:, 16);
v_before_ez = vacuum_data(:, 16);
p_after_ex = plasma_data(:, 20);
v_after_ex = vacuum_data(:, 20);
% 二维输出列：4=d2_Ez(230,120)，6=d2_Ey(231,121)。
% 它们分别与三维透射侧 Ez、Ex 对应。
p_d2_ez = plasma_data(:, 4);
v_d2_ez = vacuum_data(:, 4);
p_d2_ey = plasma_data(:, 6);
v_d2_ey = vacuum_data(:, 6);

% 去均值只影响直流点；保留完整时域记录，避免对不同到达时刻施加
% 不同的窗函数权重。
p_before_ex = p_before_ex - mean(p_before_ex);
v_before_ex = v_before_ex - mean(v_before_ex);
p_before_ez = p_before_ez - mean(p_before_ez);
v_before_ez = v_before_ez - mean(v_before_ez);
p_after_ex = p_after_ex - mean(p_after_ex);
v_after_ex = v_after_ex - mean(v_after_ex);
p_d2_ez = p_d2_ez - mean(p_d2_ez);
v_d2_ez = v_d2_ez - mean(v_d2_ez);
p_d2_ey = p_d2_ey - mean(p_d2_ey);
v_d2_ey = v_d2_ey - mean(v_d2_ey);

P_before_ex = fft(p_before_ex, N);
V_before_ex = fft(v_before_ex, N);
P_before_ez = fft(p_before_ez, N);
V_before_ez = fft(v_before_ez, N);
P_after_ex = fft(p_after_ex, N);
V_after_ex = fft(v_after_ex, N);
P_d2_ez = fft(p_d2_ez, N);
V_d2_ez = fft(v_d2_ez, N);
P_d2_ey = fft(p_d2_ey, N);
V_d2_ey = fft(v_d2_ey, N);

frequency_all = (0:N-1).' / (N * dt);
positive_band = frequency_all > 0 & frequency_all <= fmax;
frequency_hz = frequency_all(positive_band);
frequency_ghz = frequency_hz / 1e9;

reference_spectrum = abs(V_before_ex(positive_band));
reference_relative_db = 20 * log10(reference_spectrum / max(reference_spectrum));
source_valid = reference_relative_db >= -40;

T_sim_ex = P_before_ex(positive_band) ./ V_before_ex(positive_band);
T_sim_ez = P_before_ez(positive_band) ./ V_before_ez(positive_band);
T_d2_ey = P_d2_ey(positive_band) ./ V_d2_ey(positive_band);
T_d2_ez = P_d2_ez(positive_band) ./ V_d2_ez(positive_band);

% 入射侧探针包含“入射 + 反射”，不是纯入射源。这里保留其 plasma/free
% 比值作为反射干涉诊断，不用它归一化主透射系数。
T_upstream_ex = P_after_ex(positive_band) ./ V_after_ex(positive_band);

%% 三层理论模型：参数来自当前 tset02.m 的二维分层设置
electron_density = [3e19; 3e18; 3e17];  % m^-3
collision_frequency_hz = 2e9;           % 理论函数使用 Hz，不再乘 2*pi
incident_angle_deg = 45;
total_thickness_m = 0.006813465;
layer_count = 3;
layer_thickness_m = total_thickness_m / layer_count;

T_theory_tm = complex(zeros(size(frequency_hz)));
T_theory_tm_raw = complex(zeros(size(frequency_hz)));
T_theory_vacuum_raw = complex(zeros(size(frequency_hz)));

for index = 1:numel(frequency_hz)
    f = frequency_hz(index);
    [~, tm_plasma] = transmission_fuction_test( ...
        f, electron_density, collision_frequency_hz, ...
        layer_thickness_m, incident_angle_deg, layer_count);
    [~, tm_vacuum] = transmission_fuction_test( ...
        f, zeros(layer_count, 1), collision_frequency_hz, ...
        layer_thickness_m, incident_angle_deg, layer_count);

    % transmission_fuction_test 额外包含横向射线位移相位。
    % 固定 (x,y) 探针需要先移除该项，再进行 plasma/vacuum 归一化。
    lateral_plasma = ray_shift( ...
        f, electron_density, collision_frequency_hz, ...
        layer_thickness_m, incident_angle_deg);
    lateral_vacuum = ray_shift( ...
        f, zeros(layer_count, 1), collision_frequency_hz, ...
        layer_thickness_m, incident_angle_deg);
    k_tangential = 2 * pi * f / 299792458 * sind(incident_angle_deg);

    tm_plasma_same_point = tm_plasma * exp(1i * k_tangential * lateral_plasma);
    tm_vacuum_same_point = tm_vacuum * exp(1i * k_tangential * lateral_vacuum);

    T_theory_tm(index) = tm_plasma_same_point / tm_vacuum_same_point;
    T_theory_tm_raw(index) = tm_plasma;
    T_theory_vacuum_raw(index) = tm_vacuum;
end

%% 幅度、相位与误差
sim_ex_db = 20 * log10(abs(T_sim_ex));
sim_ez_db = 20 * log10(abs(T_sim_ez));
d2_ey_db = 20 * log10(abs(T_d2_ey));
d2_ez_db = 20 * log10(abs(T_d2_ez));
theory_db = 20 * log10(abs(T_theory_tm));

sim_phase_wrapped_deg = angle(T_sim_ex) * 180 / pi;
theory_phase_wrapped_deg = angle(T_theory_tm) * 180 / pi;
d2_phase_wrapped_deg = angle(T_d2_ey) * 180 / pi;
sim_phase_unwrapped_deg = unwrap(angle(T_sim_ex)) * 180 / pi;
theory_phase_unwrapped_deg = unwrap(angle(T_theory_tm)) * 180 / pi;
d2_phase_unwrapped_deg = unwrap(angle(T_d2_ey)) * 180 / pi;
phase_error_deg = angle(T_sim_ex ./ T_theory_tm) * 180 / pi;
d2_phase_error_deg = angle(T_d2_ey ./ T_theory_tm) * 180 / pi;
sim_d2_phase_error_deg = angle(T_sim_ex ./ T_d2_ey) * 180 / pi;

amplitude_error_db = sim_ex_db - theory_db;
amplitude_rmse_db = sqrt(mean(amplitude_error_db(source_valid).^2));
phase_rmse_deg = sqrt(mean(phase_error_deg(source_valid).^2));
d2_amplitude_rmse_db = sqrt(mean((d2_ey_db(source_valid) - theory_db(source_valid)).^2));
d2_phase_rmse_deg = sqrt(mean(d2_phase_error_deg(source_valid).^2));
sim_d2_amplitude_rmse_db = sqrt(mean((sim_ex_db(source_valid) - d2_ey_db(source_valid)).^2));
sim_d2_phase_rmse_deg = sqrt(mean(sim_d2_phase_error_deg(source_valid).^2));
ex_ez_rmse_db = sqrt(mean((sim_ex_db(source_valid) - sim_ez_db(source_valid)).^2));
upstream_max_deviation_db = max(abs(20 * log10(abs(T_upstream_ex(source_valid)))));

high_band = source_valid & frequency_hz >= 80e9;
mid_band = source_valid & frequency_hz >= 15e9 & frequency_hz <= 60e9;
high_band_amplitude_rmse_db = sqrt(mean(amplitude_error_db(high_band).^2));
high_band_phase_rmse_deg = sqrt(mean(phase_error_deg(high_band).^2));
mid_band_amplitude_rmse_db = sqrt(mean(amplitude_error_db(mid_band).^2));
mid_band_phase_rmse_deg = sqrt(mean(phase_error_deg(mid_band).^2));

%% 图 1：透射系数幅度
font_name = 'Microsoft YaHei UI';
color_theory = [0.86, 0.12, 0.12];
color_sim = [0.06, 0.28, 0.75];
color_check = [0.35, 0.35, 0.35];
color_error = [0.12, 0.55, 0.28];

fig_mag = figure('Color', 'w', 'Units', 'pixels', 'Position', [80, 80, 1400, 780]);
layout_mag = tiledlayout(fig_mag, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

ax1 = nexttile(layout_mag, 1);
plot(ax1, frequency_ghz, abs(T_theory_tm), '-', 'Color', color_theory, 'LineWidth', 1.8);
hold(ax1, 'on');
plot(ax1, frequency_ghz, abs(T_d2_ey), '-', 'Color', color_error, 'LineWidth', 1.35);
plot(ax1, frequency_ghz, abs(T_sim_ex), 'o-', 'Color', color_sim, ...
    'LineWidth', 1.25, 'MarkerSize', 3.5, 'MarkerFaceColor', 'w');
plot(ax1, frequency_ghz, abs(T_sim_ez), '--', 'Color', color_check, 'LineWidth', 1.0);
style_axis(ax1, font_name);
ylabel(ax1, '|T|');
title(ax1, '复透射系数幅度（同一透射侧探针：等离子体 / 真空）', 'FontWeight', 'normal');
legend(ax1, '三层理论 TM', '二维 FDTD Ey', '三维 FDTD Ex（主结果）', '三维 FDTD Ez（分量核查）', ...
    'Location', 'northeast', 'Box', 'on');

ax2 = nexttile(layout_mag, 2);
plot(ax2, frequency_ghz, theory_db, '-', 'Color', color_theory, 'LineWidth', 1.8);
hold(ax2, 'on');
plot(ax2, frequency_ghz, d2_ey_db, '-', 'Color', color_error, 'LineWidth', 1.35);
plot(ax2, frequency_ghz, sim_ex_db, 'o-', 'Color', color_sim, ...
    'LineWidth', 1.25, 'MarkerSize', 3.5, 'MarkerFaceColor', 'w');
plot(ax2, frequency_ghz, sim_ez_db, '--', 'Color', color_check, 'LineWidth', 1.0);
style_axis(ax2, font_name);
ylabel(ax2, '20log_{10}|T| / dB');
title(ax2, sprintf('幅度 RMSE：三维-理论 %.3f dB；二维-理论 %.3f dB；三维-二维 %.3f dB', ...
    amplitude_rmse_db, d2_amplitude_rmse_db, sim_d2_amplitude_rmse_db), ...
    'FontWeight', 'normal');
legend(ax2, '三层理论 TM', '二维 FDTD Ey', '三维 FDTD Ex（主结果）', '三维 FDTD Ez（分量核查）', ...
    'Location', 'southeast', 'Box', 'on');

sgtitle(layout_mag, sprintf([ ...
    '0° 代码分量（global Ex=-d2 Ey）与理论 TM 对比；入射角 45°；' ...
    'N_e=[3e19,3e18,3e17] m^{-3}；\\nu_c=2 GHz；L=6.813 mm']), ...
    'FontName', font_name, 'FontSize', 13, 'FontWeight', 'normal', 'Interpreter', 'tex');

magnitude_figure = fullfile(workdir, '三维0度极化_透射系数与理论对比.png');
exportgraphics(fig_mag, magnitude_figure, 'Resolution', 200);

%% 图 2：相位透射系数
fig_phase = figure('Color', 'w', 'Units', 'pixels', 'Position', [100, 60, 1450, 900]);
layout_phase = tiledlayout(fig_phase, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

ax3 = nexttile(layout_phase, 1);
plot(ax3, frequency_ghz, theory_phase_wrapped_deg, '-', ...
    'Color', color_theory, 'LineWidth', 1.8);
hold(ax3, 'on');
plot(ax3, frequency_ghz, d2_phase_wrapped_deg, '-', ...
    'Color', color_error, 'LineWidth', 1.35);
plot(ax3, frequency_ghz, sim_phase_wrapped_deg, 'o-', ...
    'Color', color_sim, 'LineWidth', 1.25, 'MarkerSize', 3.5, 'MarkerFaceColor', 'w');
style_axis(ax3, font_name);
ylabel(ax3, '相位 / deg');
ylim(ax3, [-180, 180]);
title(ax3, '包裹相位透射系数', 'FontWeight', 'normal');
legend(ax3, '三层理论 TM', '二维 FDTD Ey', '三维 FDTD Ex', 'Location', 'northeast', 'Box', 'on');

ax4 = nexttile(layout_phase, 2);
plot(ax4, frequency_ghz, theory_phase_unwrapped_deg, '-', ...
    'Color', color_theory, 'LineWidth', 1.8);
hold(ax4, 'on');
plot(ax4, frequency_ghz, d2_phase_unwrapped_deg, '-', ...
    'Color', color_error, 'LineWidth', 1.35);
plot(ax4, frequency_ghz, sim_phase_unwrapped_deg, 'o-', ...
    'Color', color_sim, 'LineWidth', 1.25, 'MarkerSize', 3.5, 'MarkerFaceColor', 'w');
style_axis(ax4, font_name);
ylabel(ax4, '展开相位 / deg');
title(ax4, '展开相位透射系数', 'FontWeight', 'normal');
legend(ax4, '三层理论 TM', '二维 FDTD Ey', '三维 FDTD Ex', 'Location', 'best', 'Box', 'on');

ax5 = nexttile(layout_phase, 3);
plot(ax5, frequency_ghz, phase_error_deg, 'o-', ...
    'Color', color_error, 'LineWidth', 1.25, 'MarkerSize', 3.5, 'MarkerFaceColor', 'w');
hold(ax5, 'on');
yline(ax5, 0, '-', 'Color', [0.45, 0.45, 0.45], 'LineWidth', 0.8);
style_axis(ax5, font_name);
ylabel(ax5, 'FDTD - 理论 / deg');
title(ax5, sprintf('三维-理论圆周相位误差：RMSE = %.3f°（二维-理论 %.3f°）', ...
    phase_rmse_deg, d2_phase_rmse_deg), ...
    'FontWeight', 'normal');

sgtitle(layout_phase, sprintf([ ...
    '0° 代码分量与理论 TM 相位透射系数；' ...
    '同一空间参考点 plasma/free 归一化']), ...
    'FontName', font_name, 'FontSize', 13, 'FontWeight', 'normal');

phase_figure = fullfile(workdir, '三维0度极化_相位透射系数与理论对比.png');
exportgraphics(fig_phase, phase_figure, 'Resolution', 200);

%% 保存数值结果和复现信息
result_table = table( ...
    frequency_hz, frequency_ghz, reference_relative_db, source_valid, ...
    abs(T_d2_ey), abs(T_sim_ex), abs(T_sim_ez), abs(T_theory_tm), ...
    d2_ey_db, sim_ex_db, sim_ez_db, theory_db, ...
    d2_phase_wrapped_deg, sim_phase_wrapped_deg, theory_phase_wrapped_deg, ...
    sim_phase_unwrapped_deg, theory_phase_unwrapped_deg, phase_error_deg, ...
    'VariableNames', { ...
    'frequency_hz', 'frequency_ghz', 'vacuum_reference_relative_db', 'source_valid', ...
    'd2_ey_abs', 'sim_ex_abs', 'sim_ez_abs', 'theory_tm_abs', ...
    'd2_ey_db', 'sim_ex_db', 'sim_ez_db', 'theory_tm_db', ...
    'd2_phase_wrapped_deg', 'sim_phase_wrapped_deg', 'theory_phase_wrapped_deg', ...
    'sim_phase_unwrapped_deg', 'theory_phase_unwrapped_deg', 'phase_error_deg'});

csv_file = fullfile(workdir, '三维0度极化_透射系数结果.csv');
writetable(result_table, csv_file);

probe_parity_csv_file = fullfile(workdir, '二维探针与MATLAB波形核对.csv');
writetable(probe_parity_table, probe_parity_csv_file);

mat_file = fullfile(workdir, '三维0度极化_透射系数结果.mat');
save(mat_file, ...
    'frequency_hz', 'frequency_ghz', ...
    'T_d2_ey', 'T_d2_ez', 'T_sim_ex', 'T_sim_ez', 'T_theory_tm', ...
    'T_theory_tm_raw', 'T_theory_vacuum_raw', ...
    'T_upstream_ex', 'reference_relative_db', 'source_valid', ...
    'dt', 'N', 'electron_density', 'collision_frequency_hz', ...
    'incident_angle_deg', 'total_thickness_m', 'layer_thickness_m', ...
    'amplitude_rmse_db', 'phase_rmse_deg', ...
    'd2_amplitude_rmse_db', 'd2_phase_rmse_deg', ...
    'sim_d2_amplitude_rmse_db', 'sim_d2_phase_rmse_deg', 'ex_ez_rmse_db', ...
    'upstream_max_deviation_db', ...
    'high_band_amplitude_rmse_db', 'high_band_phase_rmse_deg', ...
    'mid_band_amplitude_rmse_db', 'mid_band_phase_rmse_deg', ...
    'probe_parity_table', ...
    'plasma_file', 'vacuum_file', 'matlab_plasma_file', 'matlab_vacuum_file');

summary_file = fullfile(workdir, '三维0度极化_透射系数分析摘要.txt');
fid = fopen(summary_file, 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '0° 极化二维/三维分层等离子体透射系数分析\n');
fprintf(fid, '投影关系：三维 global Ex=-二维 Ey，三维 Ez=二维 Ez；因此与理论 TM 比较。\n');
fprintf(fid, '三维主分量：Ex；列 14=d3_before_ex，列 20=d3_after_ex；第 15 列是同点 Ey，不是层后 Ex。\n');
fprintf(fid, '二维对应分量：列 6=d2_Ey(231,121)，列 4=d2_Ez(230,120)。\n');
fprintf(fid, '归一化：FFT(plasma before Ex) / FFT(vacuum before Ex)。\n');
fprintf(fid, '采样点数：%d\n', N);
fprintf(fid, 'dt：%.16g s\n', dt);
fprintf(fid, '频率分辨率：%.9g GHz\n', 1 / (N * dt) / 1e9);
fprintf(fid, '理论：TM，入射角 45 deg，三层 Ne=[3e19,3e18,3e17] m^-3，碰撞频率 2 GHz，总厚度 %.9g m。\n', total_thickness_m);
fprintf(fid, '有效频点条件：真空参考频谱不低于峰值 -40 dB；有效点 %d/%d。\n', nnz(source_valid), numel(source_valid));
fprintf(fid, '幅度 RMSE：%.9g dB\n', amplitude_rmse_db);
fprintf(fid, '相位圆周误差 RMSE：%.9g deg\n', phase_rmse_deg);
fprintf(fid, '二维 Ey / TM 理论：幅度 RMSE %.9g dB，相位 RMSE %.9g deg。\n', d2_amplitude_rmse_db, d2_phase_rmse_deg);
fprintf(fid, '三维 Ex / 二维 Ey：幅度 RMSE %.9g dB，相位 RMSE %.9g deg。\n', sim_d2_amplitude_rmse_db, sim_d2_phase_rmse_deg);
fprintf(fid, '二维探针逐样点核对（CUDA TXT vs MATLAB plmsa/v）：\n');
for probe_index = 1:6
    fprintf(fid, ['  %s (TXT 列 %d)：plasma max|diff|=%.9g, relL2=%.9g；' ...
        'vacuum max|diff|=%.9g, relL2=%.9g。\n'], ...
        probe_names(probe_index), probe_columns(probe_index), ...
        plasma_max_abs_diff(probe_index), plasma_relative_l2(probe_index), ...
        vacuum_max_abs_diff(probe_index), vacuum_relative_l2(probe_index));
end
fprintf(fid, '80-110 GHz 幅度 RMSE：%.9g dB\n', high_band_amplitude_rmse_db);
fprintf(fid, '80-110 GHz 相位 RMSE：%.9g deg\n', high_band_phase_rmse_deg);
fprintf(fid, '15-60 GHz 幅度 RMSE：%.9g dB\n', mid_band_amplitude_rmse_db);
fprintf(fid, '15-60 GHz 相位 RMSE：%.9g deg\n', mid_band_phase_rmse_deg);
fprintf(fid, 'Ex/Ez 幅度结果 RMSE：%.9g dB\n', ex_ez_rmse_db);
fprintf(fid, '入射侧探针含反射干涉，plasma/free 最大幅度偏差：%.9g dB；不能作为纯入射源。\n', upstream_max_deviation_db);
fprintf(fid, '幅度图：%s\n', magnitude_figure);
fprintf(fid, '相位图：%s\n', phase_figure);
fprintf(fid, 'CSV：%s\n', csv_file);
fprintf(fid, '二维探针核对 CSV：%s\n', probe_parity_csv_file);
fprintf(fid, 'MAT：%s\n', mat_file);
clear cleanup;

fprintf('\n分析完成。\n');
fprintf('N=%d, dt=%.16g s, df=%.9g GHz, 有效频点=%d/%d\n', ...
    N, dt, 1 / (N * dt) / 1e9, nnz(source_valid), numel(source_valid));
fprintf('幅度 RMSE=%.9g dB\n', amplitude_rmse_db);
fprintf('相位 RMSE=%.9g deg\n', phase_rmse_deg);
fprintf('二维 Ey / TM 理论幅度/相位 RMSE=%.9g dB / %.9g deg\n', ...
    d2_amplitude_rmse_db, d2_phase_rmse_deg);
fprintf('三维 Ex / 二维 Ey 幅度/相位 RMSE=%.9g dB / %.9g deg\n', ...
    sim_d2_amplitude_rmse_db, sim_d2_phase_rmse_deg);
fprintf('二维探针与 MATLAB 波形核对 CSV=%s\n', probe_parity_csv_file);
fprintf('80-110 GHz 幅度/相位 RMSE=%.9g dB / %.9g deg\n', ...
    high_band_amplitude_rmse_db, high_band_phase_rmse_deg);
fprintf('15-60 GHz 幅度/相位 RMSE=%.9g dB / %.9g deg\n', ...
    mid_band_amplitude_rmse_db, mid_band_phase_rmse_deg);
fprintf('Ex/Ez 幅度一致性 RMSE=%.9g dB\n', ex_ez_rmse_db);
fprintf('入射侧探针含反射干涉，plasma/free 最大幅度偏差=%.9g dB\n', upstream_max_deviation_db);
fprintf('幅度图=%s\n', magnitude_figure);
fprintf('相位图=%s\n', phase_figure);
fprintf('CSV=%s\n', csv_file);
fprintf('MAT=%s\n', mat_file);
fprintf('摘要=%s\n', summary_file);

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

function style_axis(ax, font_name)
set(ax, ...
    'FontName', font_name, ...
    'FontSize', 9, ...
    'LineWidth', 0.8, ...
    'Box', 'on', ...
    'Layer', 'top', ...
    'XGrid', 'on', ...
    'YGrid', 'on', ...
    'GridAlpha', 0.25);
xlim(ax, [0, 110]);
xticks(ax, 0:10:110);
xlabel(ax, '频率 / GHz');
end
