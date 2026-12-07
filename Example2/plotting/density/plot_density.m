function plot_density(scenePath)
% Plot the retained LiH density as nested cutaway isosurfaces.
arguments
    scenePath (1, 1) string
end

%% Load the sampled numerical field
data = load(fullfile(fileparts(scenePath), 'lih_density.mat'));
figureSize = [4.8, 3.0];
levels = [0.03, 0.10, 0.30, 1.00];
opacity = [0.08, 0.20, 0.55, 0.95];
colorLimits = log10(levels([1, end]));
colors = interp1([0, 0.3, 1], [210, 231, 188; 68, 126, 164; 16, 136, 157] / 255, linspace(0, 1, 256));
[X, Y, Z] = meshgrid(data.x, data.y, data.z);
[Nx, Ny, Nz] = gradient(data.rho, data.x, data.y, data.z);

%% Draw the open density shells
fig = figure('Color', 'w', 'WindowStyle', 'normal', 'Units', 'inches', ...
    'Position', [1, 1, figureSize], 'PaperUnits', 'inches', ...
    'PaperPosition', [0, 0, figureSize], 'PaperSize', figureSize, 'PaperPositionMode', 'manual', 'Visible', 'off');
ax = axes(fig, 'Position', [0.015, 0.04, 0.79, 0.91], ...
    'FontName', 'Times New Roman', 'FontUnits', 'points', 'FontSize', 11);
hold(ax, 'on');
colormap(ax, colors);
clim(ax, colorLimits);
for index = 1:numel(levels)
    geometry = isosurface(X, Y, Z, data.rho, levels(index));
    colorIndex = 1 + round(255 * (log10(levels(index)) - colorLimits(1)) / diff(colorLimits));
    surface = patch(ax, geometry, 'FaceColor', colors(colorIndex, :), ...
        'FaceAlpha', opacity(index), 'EdgeColor', 'none', 'FaceLighting', 'gouraud', 'AmbientStrength', 0.55, ...
        'DiffuseStrength', 0.65, 'SpecularStrength', 0.15, 'SpecularExponent', 20);
    vertices = geometry.vertices;
    surface.VertexNormals = -[ ...
        interp3(data.x, data.y, data.z, Nx, vertices(:, 1), vertices(:, 2), vertices(:, 3)), ...
        interp3(data.x, data.y, data.z, Ny, vertices(:, 1), vertices(:, 2), vertices(:, 3)), ...
        interp3(data.x, data.y, data.z, Nz, vertices(:, 1), vertices(:, 2), vertices(:, 3))];
end
axis(ax, 'equal');
axis(ax, 'off');
view(ax, 20, 75);
camproj(ax, 'orthographic');
xlim(ax, [-3.0, 6.0]);
ylim(ax, [-3.2, 3.2]);
zlim(ax, [0, 3.2]);
camtarget(ax, [1.4, 0, 0.5]);
camzoom(ax, 1.50);
camlight(ax, 'headlight');
drawnow;
scene = print(fig, '-RGBImage', '-r600');
save(scenePath, 'scene', '-v7');
close(fig);
end
