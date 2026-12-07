function plot_sparsity(output, result)
% Plot the Q8 trace block and Schur complement with a shared magnitude scale.
arguments
    output (1, 1) string = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'figures')
    result (1, 1) string = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'result')
end
data = load(fullfile(result, 'schur', 'sparsity.mat'));
colors = readmatrix(fullfile(fileparts(mfilename('fullpath')), 'viridis.csv'));
if ~isfolder(output)
    mkdir(output);
end
images = {data.trace_image, data.schur_image};
positive = [data.trace_image(data.trace_image > 0); data.schur_image(data.schur_image > 0)];
colorLimits = [min(positive), max(positive)];
names = {'trace_block.pdf', 'schur_complement.pdf'};
pageSize = [278.75, 229];
for panel = 1:2
    fig = figure('Visible', 'off', 'Color', 'w', 'Renderer', 'painters', ...
        'Units', 'points', 'Position', [72, 72, pageSize]);
    ax = axes(fig, 'Units', 'points', 'Position', [33, 27, 190, 190]);
    draw_panel(ax, images{panel}, data.trace_dofs, colorLimits, colors);
    exportgraphics(fig, fullfile(output, names{panel}), 'ContentType', 'vector', ...
        'BackgroundColor', 'white', 'Units', 'points', ...
        'Width', pageSize(1), 'Height', pageSize(2), 'Padding', 'figure');
    close(fig);
end
end

function draw_panel(ax, pixels, dimension, colorLimits, colors)
% Map the stored magnitudes to opaque RGB pixels on a common logarithmic scale.
pixels = double(pixels);
dimension = double(dimension);
scaled = (log10(max(pixels, colorLimits(1))) - log10(colorLimits(1))) / diff(log10(colorLimits));
indices = min(floor(scaled * size(colors, 1)) + 1, size(colors, 1));
rgb = uint8(round(255 * colors(indices(:), :)));
rgb(pixels(:) == 0, :) = 255;
rgb = reshape(rgb, [size(pixels), 3]);
step = dimension / size(pixels, 1);
image(ax, [step/2, dimension-step/2], [step/2, dimension-step/2], rgb);
colormap(ax, colors);
clim(ax, colorLimits);
axis(ax, 'image');
ticks = 0:2000:dimension;
labels = ["", compose('%d', ticks(2:end))];
set(ax, 'XLim', [0, dimension], 'YLim', [0, dimension], ...
    'XAxisLocation', 'top', 'XTick', ticks, 'XTickLabel', [], 'YTick', ticks, 'YTickLabel', labels, ...
    'ColorScale', 'log', 'Color', 'w', ...
    'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1, ...
    'TickDir', 'out', 'Box', 'off', 'XMinorTick', 'off', 'YMinorTick', 'off');
grid(ax, 'off');
line(ax, [0, dimension], [dimension, dimension], 'Color', ax.XColor, 'LineWidth', ax.LineWidth, ...
    'Clipping', 'off', 'HandleVisibility', 'off');
line(ax, [dimension, dimension], [0, dimension], 'Color', ax.YColor, 'LineWidth', ax.LineWidth, ...
    'Clipping', 'off', 'HandleVisibility', 'off');
bar = colorbar(ax, 'Units', 'points', 'Position', [237, 27, 11, 190]);
bar.Ticks = [1e-10, 1e-5, 1];
bar.FontSize = 11;
bar.TickLabelInterpreter = 'latex';
bar.TickLabels = {'$10^{-10}$', '$10^{-5}$', '$10^{0}$'};
ax.Position = [33, 27, 190, 190];
origin = -0.037 * dimension;
text(ax, [origin, ticks(2:end)], repmat(origin, 1, numel(ticks)), ["0", labels(2:end)], ...
    'FontName', ax.FontName, 'FontSize', ax.FontSize, ...
    'Color', ax.XColor, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'Clipping', 'off');
end
