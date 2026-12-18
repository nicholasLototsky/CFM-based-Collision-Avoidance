clear; clc; close all;
set(groot, 'DefaultAxesFontName', 'Times New Roman')
set(groot, 'DefaultAxesFontSize', 11)
set(groot, 'DefaultTextInterpreter', 'latex');
set(groot, 'DefaultAxesTickLabelInterpreter', 'latex');
set(groot, 'DefaultLegendInterpreter', 'latex')
colors = get(groot, 'DefaultAxesColorOrder');


center_lat = 33.76945;
center_lon = -118.16689;
m2ft = 3.28084;
ms2knots = 1.94384;
m2nmi = 0.000539957;
spheroid = wgs84Ellipsoid('meter');


%% Plot All Trajectories
filepath = "training_trajectories.csv";
n_trajs = 20000;
num_points = 12;
data = readtable(filepath);

x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);

for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;
figure
gx = geoaxes;
geobasemap(gx, 'satellite')
hold(gx, 'on')

for ind = 1:size(lat, 1)
    geoplot(gx, lat(ind, :), lon(ind, :), 'LineWidth', 1, ...
        'Color', [0 0 1 0.3], 'MarkerFaceColor', 'b')
end
geobasemap satellite

%% Plot Full Training Trajectories
folder = "Output Trajectories";
files = dir(fullfile(folder, "*.csv"));
figure()
gx = geoaxes;
geobasemap(gx, 'satellite')
hold(gx, 'on')
nchar = 0;
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [colors(2, :)])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [colors(1, :)])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [colors(4, :)])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [colors(5, :)])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [colors(7, :)])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [0 0 0])
for ind = 1:length(files)
    data = readtable(folder + "/" + files(ind).name);
    lat = table2array(data(:, 5));
    lon = table2array(data(:, 6));
    h = table2array(data(:, 15));
    
    % Determine the color
    % Blue: LAX arrival or departure
    lax_lat = 33.942547;
    lax_lon = -118.410796;
    sna_lat = 33.677140;
    sna_lon = -117.867808;
    lgb_lat = 33.817614;
    lgb_lon = -118.151337;

    [x_lax, y_lax, ~] = geodetic2ned(lat, lon, 0, lax_lat, lax_lon, 0, spheroid);
    [x_sna, y_sna, ~] = geodetic2ned(lat, lon, 0, sna_lat, sna_lon, 0, spheroid);
    [x_lgb, y_lgb, ~] = geodetic2ned(lat, lon, 0, lgb_lat, lgb_lon, 0, spheroid);
    
    col = [0 0 0 0.2];
    if (sqrt(x_lax(1)^2 + y_lax(1)^2) < 3000) 
        col = [colors(2, :) 0.3];
    elseif (sqrt(x_lax(end)^2 + y_lax(end)^2) < 3000)
        col = [colors(1, :) 0.3];
    elseif (sqrt(x_sna(1)^2 + y_sna(1)^2) < 3000) || (sqrt(x_sna(end)^2 + y_sna(end)^2) < 3000)
        col = [colors(4, :) 0.4];
    elseif (sqrt(x_lgb(1)^2 + y_lgb(1)^2) < 3000) || (sqrt(x_lgb(end)^2 + y_lgb(end)^2) < 3000)
        col = [colors(5, :) 0.6];
    elseif (h(1) < 500 || h(end) < 500)
        col = [colors(7, :) 0.5];
    end
    geoplot(gx, lat, lon, 'LineWidth', 1, ...
        'Color', col)
    fprintf(repmat('\b', 1, nchar));
    nchar = fprintf('Progress: %.0f%%', 100*ind/length(files));
end
legend('LAX Departures', 'LAX Arrivals', 'SNA Operations', 'LGB Operations', ...
    'Other Local Airports', 'Overflights', 'location', 'southeast', 'fontsize', 14)
fprintf('\n')
geobasemap satellite
gx.LatitudeAxis.Visible = 'off';
gx.LongitudeAxis.Visible = 'off';
grid(gx, 'off')
gx.Position = gx.OuterPosition;

%% Plot TCAS Actions
file       = 'Evaluation Scenarios/IFRVFR3_results.csv';
labelEvery = 2;                         % label every Nth sample
modelName  = ["TCAS", "CFM"];           % model 1 (N,O), model 2 (R,S)
alertCols  = [14 15; 18 19];            % [aircraft 1, aircraft 2] per model

T  = readtable(file, 'ReadVariableNames', false, 'Delimiter', ',');
t  = T{:,1};
x1 = T{:,2};  y1 = T{:,3};  h1 = T{:,4};    % x = east (nmi), y = north (nmi)
x2 = T{:,8};  y2 = T{:,9};  h2 = T{:,10};   % h in ft
n  = numel(t);
dh = h2 - h1;                               % + means aircraft 2 is higher

[lat1, lon1] = ned2geodetic(y1*1852, x1*1852, -h1/m2ft, center_lat, center_lon, 0, spheroid);
[lat2, lon2] = ned2geodetic(y2*1852, x2*1852, -h2/m2ft, center_lat, center_lon, 0, spheroid);

% Closest approach (3D) among the recorded samples
slant = sqrt((x2-x1).^2 + (y2-y1).^2 + (dh/6076.12).^2);
[~, kc] = min(slant);

% Common map limits with a margin
pad    = 0.01;                              % deg
latLim = [min([lat1; lat2])-pad, max([lat1; lat2])+pad];
lonLim = [min([lon1; lon2])-pad, max([lon1; lon2])+pad];

idx = unique([1:labelEvery:n, n]);          % samples to label

fig = figure('Color', 'w');
tl = tiledlayout(fig, 1, 2, 'Padding', 'none', 'TileSpacing', 'none');
ax  = gobjects(1,2);

ax(1) = geoaxes(tl);
ax(1).Layout.Tile = 1;
geobasemap(ax(1), 'satellite');
hold(ax(1), 'on');

ax(2) = geoaxes(tl);
ax(2).Layout.Tile = 2;
geobasemap(ax(2), 'satellite');
hold(ax(2), 'on');


n_trajs = 10;
num_points = 12;
filepath = "Generated Trajectories/test20025.csv";
x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);
data = readtable(filepath);
for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
spheroid = wgs84Ellipsoid('meter');
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;


for ind = 1:size(lat, 1)
    geoplot(ax(2), lat(ind, :), lon(ind, :), 'LineWidth', 1, ...
        'Color', [0 0 1 0.5])
end

filepath = "Generated Trajectories/test20026.csv";
x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);
data = readtable(filepath);
for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;


for ind = 1:size(lat, 1)
    geoplot(ax(2), lat(ind, :), lon(ind, :), 'LineWidth', 1, ...
        'Color', [1 0 0 0.5])
end

T  = readtable(file, 'ReadVariableNames', false, 'Delimiter', ',');
t  = T{:,1};
x1 = T{:,2};  y1 = T{:,3};  h1 = T{:,4};    % x = east (nmi), y = north (nmi)
x2 = T{:,8};  y2 = T{:,9};  h2 = T{:,10};   % h in ft
n  = numel(t);
dh = h2 - h1;                               % + means aircraft 2 is higher

for m = 1:2
    a1 = strtrim(string(T{:, alertCols(m,1)}));
    a2 = strtrim(string(T{:, alertCols(m,2)}));


    geoplot(ax(m), lat1, lon1, 'k-',  'LineWidth', 1.2, 'HandleVisibility', 'off');
    geoplot(ax(m), lat2, lon2, 'k--', 'LineWidth', 1.2, 'HandleVisibility', 'off');

    geoscatter(ax(m), lat1, lon1, 70, alertColor(a1), 'o', 'filled', ...
        'MarkerEdgeColor', 'k', 'HandleVisibility', 'off');
    geoscatter(ax(m), lat2, lon2, 70, alertColor(a2), '^', 'filled', ...
        'MarkerEdgeColor', 'k', 'HandleVisibility', 'off');

    % Time at AC1, time and relative height at AC2
    for k = idx
        if m == 2
        text(ax(m), lat1(k) - 0.001, lon1(k) + 0.001, sprintf('  %g s', t(k)), ...
            'Color', alertColor(a1(k)), 'FontSize', 12);
        else
        text(ax(m), lat2(k) - 0.007, lon2(k) + 0.001, ...
    {sprintf('  %g s', t(k)), ...
     sprintf('  %sh %+.0f ft', char(916), dh(k))}, ...
    'Color', alertColor(a2(k)), 'FontSize', 12, 'Interpreter', 'none');
        end
    end

    % Closest approach connector
  %  geoplot(ax(m), [lat1(kc) lat2(kc)], [lon1(kc) lon2(kc)], 'm:', ...
   %     'LineWidth', 2, 'HandleVisibility', 'off');
    %text(ax(m), mean([lat1(kc) lat2(kc)]), mean([lon1(kc) lon2(kc)]), ...
     %   sprintf('CPA %g s: %.2f nmi, %sh %+.0f ft', t(kc), ...
     %   hypot(x2(kc)-x1(kc), y2(kc)-y1(kc)), char(916), dh(kc)), ...
      %  'Color', 'm', 'FontWeight', 'bold', 'BackgroundColor', 'w', ...
      %  'Interpreter', 'none');

    % Legend entries
    geoplot(ax(m), NaN, NaN, 'ko', 'MarkerFaceColor', 'w', 'DisplayName', 'Aircraft 1');
    geoplot(ax(m), NaN, NaN, 'k^', 'MarkerFaceColor', 'w', 'DisplayName', 'Aircraft 2');
    for s = ["CoC", "TA", "RA"]
        geoplot(ax(m), NaN, NaN, 's', 'MarkerSize', 10, 'Color', 'k', ...
            'MarkerFaceColor', alertColor(s), 'DisplayName', char(s));
    end
    legend(ax(m), 'Location', 'southwest', 'fontsize', 12);

    geolimits(ax(m), latLim, lonLim);
    p = ax(m).Position;               % [left bottom width height], normalized to figure
    annotation(ancestor(ax(m),'figure'), 'textbox', ...
        [p(1), p(2)+0.01, p(3), 0.05], ...
        'String', modelName(m), ...
        'EdgeColor', 'none', ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'top', 'color', 'w', 'fontsize', 14);
end

ax(1).LatitudeAxis.Visible = 'off';
ax(2).LatitudeAxis.Visible = 'off';
ax(1).LongitudeAxis.Visible = 'off';
ax(2).LongitudeAxis.Visible = 'off';
ax(1).InnerPosition = [0    0 0.5 1];
ax(2).InnerPosition = [0.5  0 0.5 1];

function c = alertColor(a)
    c = repmat([0.2 0.9 0.2], numel(a), 1);                  % CoC = green
    c(a == "TA", :) = repmat([1.0 0.75 0.0], sum(a == "TA"), 1);
    c(a == "RA", :) = repmat([1.0 0.1 0.1], sum(a == "RA"), 1);
end



%%

n_trajs = 20;
num_points = 12;
filepath = "Generated Trajectories/test20006.csv";
x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);
data = readtable(filepath);
for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
spheroid = wgs84Ellipsoid('meter');
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;
figure
gx = geoaxes;
geobasemap(gx, 'satellite')
hold(gx, 'on')
    geoplot(gx, center_lat, center_lon, 'r-o', 'linewidth', 1, 'markerfacecolor', 'w', 'color', [0 0 0])

    geoplot(gx, center_lat, center_lon, '-o', 'LineWidth', 1, ...
        'Color', [0 0 1], 'MarkerFaceColor', 'b')
for ind = 1:size(lat, 1)
    geoplot(gx, lat(ind, :), lon(ind, :), '-o', 'LineWidth', 1, ...
        'Color', [0 0 1 0.3], 'MarkerFaceColor', 'b')
end
geoplot(gx, lat(end, :), lon(end, :), 'r-o', 'linewidth', 1, 'markerfacecolor', 'w', 'color', [1 1 1])
geobasemap satellite

legend('True Trajectory', 'Generated Trajectories', 'fontsize', 14)
gx.LatitudeAxis.Visible = 'off';
gx.LongitudeAxis.Visible = 'off';
grid(gx, 'off')
gx.Position = gx.OuterPosition;

%% NMAC Example

n_trajs = 20;
num_points = 12;
filepath = "Generated Trajectories/test20023.csv";
x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);
data = readtable(filepath);
for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
spheroid = wgs84Ellipsoid('meter');
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;
figure
gx = geoaxes;
geobasemap(gx, 'satellite')
hold(gx, 'on')
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [0 0 1])
geoplot(gx, center_lat, center_lon, 'LineWidth', 1, ...
        'Color', [1 0 0])

for ind = 1:size(lat, 1)
    geoplot(gx, lat(ind, :), lon(ind, :), 'LineWidth', 1, ...
        'Color', [0 0 1 0.8])
end
geobasemap satellite


filepath = "Generated Trajectories/test20024.csv";
x = zeros(n_trajs+1, num_points);
y = zeros(n_trajs+1, num_points);
z = zeros(n_trajs+1, num_points);
V = zeros(n_trajs+1, num_points);
t = zeros(n_trajs+1, num_points);
heading = zeros(n_trajs+1, num_points);
vv = zeros(n_trajs+1, num_points);
data = readtable(filepath);
for ind = 1:(n_trajs+1)
    x(ind, :) = [table2array(data(ind, 2:7:end))] / m2nmi;
    y(ind, :) = [table2array(data(ind, 3:7:end))] / m2nmi;
    z(ind, :) = [table2array(data(ind, 4:7:end))] / m2ft;
    t(ind, :) = [table2array(data(ind, 1:7:end))];
    V(ind, :) = [table2array(data(ind, 5:7:end))];
    heading(ind, :) = [table2array(data(ind, 6:7:end))];
    vv(ind, :) = [table2array(data(ind, 7:7:end))];
end
[lat, lon, h] = ned2geodetic(y, x, -z, center_lat, center_lon, 0, spheroid);
x = x * m2nmi;
y = y * m2nmi;
z = z * m2ft;

for ind = 1:size(lat, 1)
    geoplot(gx, lat(ind, :), lon(ind, :), 'LineWidth', 1, ...
        'Color', [1 0 0 0.8])
end

legend('Aircraft 1', 'Aircraft 2', 'fontsize', 14)
gx.LatitudeAxis.Visible = 'off';
gx.LongitudeAxis.Visible = 'off';
grid(gx, 'off')
gx.Position = gx.OuterPosition;
