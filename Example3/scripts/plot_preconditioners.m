function plot_preconditioners(output, result)
% Plot the saved methane preconditioner comparisons as three independent PDFs.
arguments
    output (1, 1) string = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'figures')
    result (1, 1) string = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'result')
end
clc;

%% Load the measured results
comparison = fullfile(result, 'preconditioners', 'data');
residual = fullfile(result, 'residual');
if ~isfolder(output)
    mkdir(output);
end
methods = ["none", "jacobi", "tb_dg", "ti_sgs"];
labels = {'Unpreconditioned', 'Jacobi', 'TB-DG', 'TI-SGS'};
colors = [223, 122, 94; 60, 64, 91; 130, 178, 154; 242, 204, 142] / 255;
markers = {'o', 's', '^', 'd'};
figureSize = [6.4, 4.0];
conditionData = readtable(fullfile(comparison, 'condition.csv'), 'TextType', 'string');
timingData = readtable(fullfile(comparison, 'full_scf_timing.csv'), 'TextType', 'string');
conditionData = conditionData(conditionData.degree == 3, :);
timingData = timingData(timingData.degree == 3, :);

%% Draw condition numbers against free system degrees of freedom
[fig, ax] = comparison_figure(figureSize);
ax.Position = [0.16, 0.20, 0.81, 0.74];
handles = gobjects(1, numel(methods));
for index = 1:numel(methods)
    selected = sortrows(conditionData(conditionData.method == methods(index), :), 'Q');
    handles(index) = semilogy(ax, selected.free_dofs, selected.condition_number, ...
        'Color', colors(index, :), 'Marker', markers{index}, 'LineWidth', 1.8, 'MarkerSize', 8, 'MarkerFaceColor', 'w');
end
dof_axis(ax, conditionData.free_dofs);
ylim(ax, [0.3, 1e11]);
yticks(ax, 10.^(0:2:10));
ylabel(ax, 'Condition number', 'Interpreter', 'none', 'FontSize', 16);
key = legend(ax, handles, labels, 'Location', 'northwest', 'Interpreter', 'none', 'FontSize', 14, 'Box', 'off');
key.ItemTokenSize = [54, 14];
save_figure(fig, output, 'condition_dof.pdf');

%% Draw the measured setup and solve times
draw_timing(timingData, methods, labels, colors, markers, output, figureSize);

%% Draw the actual Q12 internal residual histories
draw_residual(residual, output, figureSize);
end

function draw_timing(timingData, methods, labels, colors, markers, output, figureSize)
% Plot the measured setup and LOBPCG totals at each adaptive level.
[fig, ax] = comparison_figure(figureSize);
ax.Position = [0.16, 0.20, 0.81, 0.74];
handles = gobjects(1, numel(methods));
for index = 1:numel(methods)
    selected = sortrows(timingData(timingData.method == methods(index), :), 'Q');
    handles(index) = semilogy(ax, selected.free_dofs, selected.construction_plus_solve_seconds, ...
        'Color', colors(index, :), 'Marker', markers{index}, 'LineWidth', 1.8, 'MarkerSize', 8, 'MarkerFaceColor', 'w');
end
dof_axis(ax, timingData.free_dofs);
ylim(ax, [0.9, 1e5]);
yticks(ax, 10.^(0:5));
ylabel(ax, 'Setup + solve time (s)', 'Interpreter', 'none', 'FontSize', 16);
key = legend(ax, handles, labels, 'Location', 'northwest', 'Interpreter', 'none', 'FontSize', 14, 'Box', 'off');
key.ItemTokenSize = [54, 14];
key.Units = 'normalized';
key.Position(1:2) = [0.589, 0.51];
save_figure(fig, output, 'timing_dof.pdf');
end

function draw_residual(residual, output, figureSize)
% Plot the saved internal residuals on a linear iteration axis.
files = {
    fullfile(residual, 'data', 'q12', 'residual_none.csv')
    fullfile(residual, 'data', 'q12', 'residual_jacobi.csv')
    fullfile(residual, 'p1', 'data', 'q12', 'residual_ti_sgs.csv')
    fullfile(residual, 'p2', 'data', 'q12', 'residual_ti_sgs.csv')
    fullfile(residual, 'p3', 'data', 'q12', 'residual_ti_sgs.csv')
    fullfile(residual, 'tb_dg', 'p3', 'data', 'q12', 'residual_tb_dg.csv')
};
labels = {'Unpreconditioned, {\it p}=3', 'Jacobi, {\it p}=3', 'TI-SGS, {\it p}=1', ...
    'TI-SGS, {\it p}=2', 'TI-SGS, {\it p}=3', 'TB-DG, {\it p}=3'};
colors = [223, 122, 94; 60, 64, 91; 33, 158, 188; 130, 178, 154; 242, 204, 142; 154, 111, 176] / 255;
[fig, ax] = comparison_figure(figureSize);
ax.Position = [0.16, 0.20, 0.81, 0.74];
ax.TickLabelInterpreter = 'tex';
ax.YScale = 'log';
handles = gobjects(1, numel(files));
for index = 1:numel(files)
    values = readtable(files{index});
    handles(index) = semilogy(ax, values.iteration, values.maximum_internal_residual, ...
        'Color', colors(index, :), 'LineStyle', '-', 'LineWidth', 1.8);
end
xlim(ax, [0, 1000]);
xticks(ax, 200:200:1000);
xticklabels(ax, compose('%d', 200:200:1000));
ylim(ax, [8e-9, 8e-2]);
yticks(ax, 10.^(-8:2:-2));
xlabel(ax, 'Iteration number', 'Interpreter', 'none', 'FontSize', 16);
ylabel(ax, 'Euclidean norm of residuals', 'Interpreter', 'none', 'FontSize', 16);
legendOrder = [1, 2, 6, 3, 4, 5];
key = legend(ax, handles(legendOrder), labels(legendOrder), 'Location', 'southwest', ...
    'Interpreter', 'tex', 'FontSize', 14, 'Box', 'off');
key.ItemTokenSize = [54, 14];
key.Units = 'normalized';
key.Position(1:2) = [0.36, 0.24];
save_figure(fig, output, 'residual_q12.pdf');
end

function [fig, ax] = comparison_figure(figureSize)
% Create a canvas with the common IGA-PW style.
fig = figure('Color', 'w', 'Renderer', 'painters', 'WindowStyle', 'normal', 'Visible', 'off', 'Units', 'inches', ...
    'Position', [1, 1, figureSize], 'PaperUnits', 'inches', ...
    'PaperPosition', [0, 0, figureSize], 'PaperSize', figureSize, 'PaperPositionMode', 'manual');
ax = axes(fig, 'Position', [0.16, 0.21, 0.80, 0.71], ...
    'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1.0, ...
    'TickDir', 'out', 'Box', 'off', ...
    'XGrid', 'off', 'YGrid', 'off', 'XMinorGrid', 'off', 'YMinorGrid', 'off', ...
    'XMinorTick', 'off', 'YMinorTick', 'off', 'TickLabelInterpreter', 'latex');
hold(ax, 'on');
end

function dof_axis(ax, values)
% Label the free unknowns of the generalized eigenvalue system.
ax.YScale = 'log';
xlim(ax, [0, 1.15 * max(values)]);
xticks(ax, 0:5000:20000);
ax.XAxis.Exponent = 4;
ax.TickLabelInterpreter = 'tex';
xlabel(ax, 'Degrees of freedom', 'Interpreter', 'none', 'FontSize', 16);
end

function save_figure(fig, output, name)
% Export the completed canvas without rerunning the numerical solvers.
ax = findobj(fig, 'Type', 'axes');
set(ax, 'XMinorTick', 'off', 'YMinorTick', 'off');
xLimits = ax.XLim;
yLimits = ax.YLim;
line(ax, xLimits, [yLimits(2), yLimits(2)], 'Color', ax.XColor, 'LineWidth', ax.LineWidth, ...
    'Clipping', 'off', 'HandleVisibility', 'off');
line(ax, [xLimits(2), xLimits(2)], yLimits, 'Color', ax.YColor, 'LineWidth', ax.LineWidth, ...
    'Clipping', 'off', 'HandleVisibility', 'off');
drawnow;
figureSize = fig.Position(3:4);
exportgraphics(fig, fullfile(output, name), 'ContentType', 'vector', 'BackgroundColor', 'white', ...
    'Units', 'inches', 'Width', figureSize(1), 'Height', figureSize(2), 'Padding', 'figure');
close(fig);
end
