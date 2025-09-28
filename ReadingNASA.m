%% Load MAT file
clear; clc; close all;
load('B0025.mat');   % Loads struct B0025

cycles = B0025.cycle;
nCycles = length(cycles);
fprintf('Total cycles in B0025: %d\n', nCycles);

%% Figure 1: Voltage vs Time (all Charge cycles)
figure;
hold on;
for i = 1:nCycles
    if strcmp(cycles(i).type, 'charge')
        t = cycles(i).data.Time;                % Time vector
        V = cycles(i).data.Voltage_measured;    % Voltage (V)
        plot(t, V, 'LineWidth', 1.2);
    end
end
xlabel('Time (s)', 'FontSize', 12);
ylabel('Voltage (V)', 'FontSize', 12);
title('All Charge Cycles: Voltage vs Time');
grid on;
hold off;

%% Figure 2: Nyquist Plot (all Impedance cycles)
figure;
hold on;
for i = 1:nCycles
    if strcmp(cycles(i).type, 'impedance')
        Z = cycles(i).data.Battery_impedance;   % Complex impedance
        plot(real(Z), -imag(Z), 'o-', 'LineWidth', 1.2);
    end
end
xlabel('Re(Z) [\Omega]', 'FontSize', 12);
ylabel('-Im(Z) [\Omega]', 'FontSize', 12);
title('All Impedance Cycles: Nyquist Plot');
grid on; axis equal;
hold off;

%% Figure 3: Re and Rct vs Cycle Index (all Impedance cycles)
Re_values = [];
Rct_values = [];
idx = [];

for i = 1:nCycles
    if strcmp(cycles(i).type, 'impedance')
        if isfield(cycles(i).data, 'Re') && isfield(cycles(i).data, 'Rct')
            Re_values(end+1)  = cycles(i).data.Re;   % ohmic resistance
            Rct_values(end+1) = cycles(i).data.Rct;  % charge transfer resistance
            idx(end+1) = i;                          % cycle index
        end
    end
end

figure;
plot(idx, Re_values, 'o-b', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
plot(idx, Rct_values, 's-r', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
xlabel('Cycle Index', 'FontSize', 12);
ylabel('Resistance (\Omega)', 'FontSize', 12);
legend('Re (Ohmic)', 'Rct (Charge Transfer)', 'Location', 'northwest');
title('Re and Rct Evolution across Impedance Cycles');
grid on;
hold off;
%% Load MAT file
clear; clc; close all;
load('B0025.mat');   % Loads struct B0025

cycles = B0025.cycle;
nCycles = length(cycles);
fprintf('Total cycles in B0025: %d\n', nCycles);

%% Figure 1: Voltage vs Time (all Charge cycles)
figure;
hold on;
for i = 1:nCycles
    if strcmp(cycles(i).type, 'charge')
        t = cycles(i).data.Time;                % Time vector
        V = cycles(i).data.Voltage_measured;    % Voltage (V)
        plot(t, V, 'LineWidth', 1.2);
    end
end
xlabel('Time (s)', 'FontSize', 12);
ylabel('Voltage (V)', 'FontSize', 12);
title('All Charge Cycles: Voltage vs Time');
grid on;
hold off;

%% Figure 2: Current vs Time (all Charge cycles)
figure;
hold on;
for i = 1:nCycles
    if strcmp(cycles(i).type, 'charge')
        t = cycles(i).data.Time;                 % Time vector
        I = cycles(i).data.Current_measured;     % Current (A)
        plot(t, I, 'LineWidth', 1.2);
    end
end
xlabel('Time (s)', 'FontSize', 12);
ylabel('Current (A)', 'FontSize', 12);
title('All Charge Cycles: Current vs Time');
grid on;
hold off;

%% Figure 3: Nyquist Plot (all Impedance cycles)
figure;
hold on;
for i = 1:nCycles
    if strcmp(cycles(i).type, 'impedance')
        Z = cycles(i).data.Battery_impedance;   % Complex impedance
        plot(real(Z), -imag(Z), 'o-', 'LineWidth', 1.2);
    end
end
xlabel('Re(Z) [\Omega]', 'FontSize', 12);
ylabel('-Im(Z) [\Omega]', 'FontSize', 12);
title('All Impedance Cycles: Nyquist Plot');
grid on; axis equal;
hold off;

%% Figure 4: Re and Rct vs Cycle Index (all Impedance cycles)
Re_values = [];
Rct_values = [];
idx = [];

for i = 1:nCycles
    if strcmp(cycles(i).type, 'impedance')
        if isfield(cycles(i).data, 'Re') && isfield(cycles(i).data, 'Rct')
            Re_values(end+1)  = cycles(i).data.Re;   % Ohmic resistance
            Rct_values(end+1) = cycles(i).data.Rct;  % Charge transfer resistance
            idx(end+1) = i;                          % Cycle index
        end
    end
end

figure;
plot(idx, Re_values, 'o-b', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
plot(idx, Rct_values, 's-r', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
xlabel('Cycle Index', 'FontSize', 12);
ylabel('Resistance (\Omega)', 'FontSize', 12);
legend('Re (Ohmic)', 'Rct (Charge Transfer)', 'Location', 'northwest');
title('Re and Rct Evolution across Impedance Cycles');
grid on;
hold off;
