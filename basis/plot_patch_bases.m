function plot_patch_bases(outputFolder)
% Plot quadratic B-splines before and after one-dimensional patch replacement.
arguments
    outputFolder (1, 1) string = fullfile(fileparts(mfilename('fullpath')), 'figures')
end
degree = 2;
parentBreaks = (0:5) / 5;
parentKnots = clamped_knots(parentBreaks, degree);
markedBasis = 4;
boxBreaks = parentKnots(markedBasis:markedBasis + degree + 1);
childInterval = boxBreaks([1, end]);
midpoints = (boxBreaks(1:end-1) + boxBreaks(2:end)) / 2;
childBreaks = sort([boxBreaks, midpoints]);
childKnots = clamped_knots(childBreaks, degree);
parentInterval = parentBreaks([1, end]);
parentColors = [223, 122, 94; 60, 64, 91; 130, 178, 154; ...
    242, 204, 142; 33, 158, 188; 155, 89, 138; 116, 112, 103] / 255;
childColors = [179, 58, 85; 52, 99, 175; 77, 122, 39; ...
    161, 139, 34; 114, 84, 178; 24, 106, 100; 187, 103, 28; 124, 73, 51] / 255;

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

%% Plot the parent basis
[fig, ax] = basis_figure(parentInterval, parentBreaks);
parentCurves = draw_basis(ax, parentKnots, degree, parentInterval, parentColors);
parentLabels = arrayfun(@(index) sprintf('$B_{%d,%d}$', index, degree), ...
    1:numel(parentCurves), 'UniformOutput', false);
show_basis_legend(ax, parentCurves, parentLabels, numel(parentCurves));
export_basis_figure(fig, fullfile(outputFolder, 'parent_basis.pdf'));

%% Plot the parent restrictions and child basis
displayKnots = sort([parentBreaks, midpoints]);
[fig, ax] = basis_figure(parentInterval, displayKnots);
xline(ax, childInterval, '--', 'Color', [0.45, 0.45, 0.45], ...
    'LineWidth', ax.LineWidth, 'HandleVisibility', 'off');
leftInterval = [parentInterval(1), childInterval(1)];
rightInterval = [childInterval(2), parentInterval(2)];
draw_basis(ax, parentKnots, degree, leftInterval, parentColors);
draw_basis(ax, parentKnots, degree, rightInterval, parentColors);
childCurves = draw_basis(ax, childKnots, degree, childInterval, childColors);
childLabels = arrayfun(@(index) sprintf('$\\widetilde{B}_{%d,%d}$', index, degree), ...
    1:numel(childCurves), 'UniformOutput', false);
text(ax, mean(childInterval), 0.90, 'Child space basis', ...
    'FontName', ax.FontName, 'FontSize', 13, ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
show_child_basis_legend(ax, childCurves, childLabels);
export_basis_figure(fig, fullfile(outputFolder, 'replacement_basis.pdf'));
end

function knots = clamped_knots(breaks, degree)
% Keep the interior breakpoints and repeat each boundary knot.
knots = [repmat(breaks(1), 1, degree + 1), breaks(2:end-1), ...
    repmat(breaks(end), 1, degree + 1)];
end

function [fig, ax] = basis_figure(interval, displayKnots)
% Set the axes and tick labels.
fig = figure('Color', 'white', 'Renderer', 'painters', 'WindowStyle', 'normal', ...
    'Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 4.8, 3.0]);
ax = axes(fig, 'Position', [0.14, 0.25, 0.82, 0.61], ...
    'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1.0, ...
    'TickDir', 'out', 'Box', 'off', 'Layer', 'top', ...
    'XGrid', 'off', 'YGrid', 'off', 'XMinorGrid', 'off', 'YMinorGrid', 'off', ...
    'XMinorTick', 'off', 'YMinorTick', 'off', 'TickLabelInterpreter', 'latex', ...
    'XLim', interval, 'YLim', [0, 1.07], 'YTick', 0:0.25:1);
hold(ax, 'on');
line(ax, ax.XLim([1, 2, 2]), ax.YLim([2, 2, 1]), ...
    'Color', ax.XColor, 'LineWidth', ax.LineWidth, ...
    'Clipping', 'off', 'HandleVisibility', 'off');
xticks(ax, displayKnots);
xticklabels(ax, fraction_tick_labels(displayKnots));
yticklabels(ax, fraction_tick_labels(ax.YTick));
axisLabelSize = 13;
coordinateLabel = xlabel(ax, '$\xi$', 'Interpreter', 'latex', 'FontSize', axisLabelSize);
coordinateLabel.Units = 'normalized';
coordinateLabel.Position = [0.5, -0.308, 0];
coordinateLabel.VerticalAlignment = 'middle';
ylabel(ax, 'Basis value', 'Interpreter', 'none', 'FontSize', axisLabelSize);
end

function curves = draw_basis(ax, knots, degree, interval, colors)
% Evaluate and plot each basis on its support within the active interval.
localKnots = knots(knots >= interval(1) & knots <= interval(2));
points = union(linspace(interval(1), interval(2), 401), localKnots).';
values = bspline_values(knots, degree, points);
basisCount = size(values, 2);
curves = gobjects(1, basisCount);
for index = 1:basisCount
    support = [knots(index), knots(index + degree + 1)];
    if support(1) >= interval(2) || support(2) <= interval(1)
        continue
    end
    onSupport = points >= support(1) & points <= support(2);
    color = colors(1 + mod(index - 1, size(colors, 1)), :);
    curves(index) = plot(ax, points(onSupport), values(onSupport, index), ...
        'Color', color, 'LineStyle', '-', 'LineWidth', 1.8);
end
end

function show_basis_legend(ax, curves, labels, columns)
% Match each plotted color to its basis function.
axesPosition = ax.Position;
key = legend(ax, curves, labels, 'Location', 'northoutside', ...
    'Orientation', 'horizontal', 'NumColumns', columns, ...
    'Interpreter', 'latex', 'FontSize', 11, 'Box', 'off', ...
    'AutoUpdate', 'off', 'IconColumnWidth', 15, 'Units', 'normalized');
drawnow;
keyPosition = key.Position;
centered = axesPosition(1) + (axesPosition(3) - keyPosition(3)) / 2;
keyPosition(1) = min(centered, 0.98 - keyPosition(3));
keyPosition(2) = axesPosition(2) + axesPosition(4) + 0.028;
key.Position = keyPosition;
ax.Position = axesPosition;
end

function show_child_basis_legend(ax, curves, labels)
% Draw the eight child legend entries.
fig = ax.Parent;
sizePt = 72 * fig.Position(3:4);
starts = linspace(7, sizePt(1) - 46, numel(curves));
legendY = 1 - 15.25 / sizePt(2);
y = (legendY - ax.Position(2)) / ax.Position(4);
for index = 1:numel(curves)
    start = starts(index);
    annotation(fig, 'line', [start, start + 15] / sizePt(1), [legendY, legendY], ...
        'Color', curves(index).Color, 'LineWidth', curves(index).LineWidth);
    x = ((start + 17.25) / sizePt(1) - ax.Position(1)) / ax.Position(3);
    text(ax, 'Units', 'normalized', 'Position', [x, y, 0], 'String', labels{index}, ...
        'Interpreter', 'latex', 'FontSize', 11, 'VerticalAlignment', 'middle', 'Clipping', 'off');
end
end

function values = bspline_values(knots, degree, points)
% Evaluate the B-spline basis by Cox–de Boor recursion.
values = double(points >= knots(1:end-1) & points < knots(2:end));
lastSpan = find(diff(knots) > 0, 1, 'last');
values(points == knots(end), lastSpan) = 1;
for order = 1:degree
    next = zeros(numel(points), size(values, 2) - 1);
    for index = 1:size(next, 2)
        leftLength = knots(index + order) - knots(index);
        if leftLength > 0
            next(:, index) = (points - knots(index)) .* values(:, index) / leftLength;
        end
        rightLength = knots(index + order + 1) - knots(index + 1);
        if rightLength > 0
            next(:, index) = next(:, index) + ...
                (knots(index + order + 1) - points) .* values(:, index + 1) / rightLength;
        end
    end
    values = next;
end
end

function labels = fraction_tick_labels(values)
% Typeset fractional ticks at the same scale as the integer ticks.
[numerators, denominators] = rat(values);
labels = compose('$%d$', numerators);
for index = find(denominators ~= 1)
    labels{index} = sprintf('$\\displaystyle\\frac{%d}{%d}$', ...
        numerators(index), denominators(index));
end
end

function export_basis_figure(fig, destination)
% Export the figure with vector graphics and consistent panel dimensions.
figureSize = fig.Position(3:4);
exportgraphics(fig, destination, 'ContentType', 'vector', 'BackgroundColor', 'white', ...
    'Units', 'inches', 'Width', figureSize(1), 'Height', figureSize(2), 'Padding', 'figure');
close(fig);
end
