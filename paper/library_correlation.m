%% =========================================================================
%  Library correlation on every dataset (one figure, four panels)
%
%  Pairwise Pearson correlation of the non-constant library columns, with
%  the regulatory Hill column last, on the data each method is fitted to:
%    synthetic Hes1 (truth n = 9, noise-free, whole periods; library and
%      delay of hes1_twin_benchmark.m),
%    Hes1 data (training window and settings of hes1_comparisons.m),
%    p53 data (element-wise median over the six cells; p53_risindy.m),
%    NF-kB data (element-wise median over the two cells; central setting
%      of nfkb_data_comparisons.m).
%  Console: every matrix, and per cell the correlation of the Hill column
%  with each other column.
%  Fast (no fitting); nothing cached.
% =========================================================================
clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));  root = fullfile(thisDir, '..');
addpath(genpath(fullfile(root, 'src')));  addpath(fullfile(root, 'paper', 'utils'));

hillR = @(d, k0, n) 1 ./ (1 + (max(d, 0)/k0).^n);           % repression (Hes1)
hillA = @(d, k0, n) max(d,0).^n ./ (k0^n + max(d,0).^n);     % activation (p53, NF-kB)
lib2  = @(x, y, H) [x, x.^2, y, y.^2, H];                    % Hes1: [M, M^2, P, P^2, H]
lib3  = @(x, y, H) [x, x.^2, y, y.^2, x.*y, H];              % p53, NF-kB: [x, x^2, y, y^2, xy, H]

% synthetic Hes1, truth n = 9 (b = 10, c = 2, a = d = 1.8, K0 = 2.7, tau = 0.3)
[t, X] = hes1_twin(1.8, 10, 2, 1.8, 2.7, 9, 0.3, 12);
Rs{1} = corrcoef(lib2(X(:,1), X(:,2), hillR(get_delayed(t, X(:,2), 0.3), 2.7, 9)));
% Hes1 data, training window
M = readmatrix(fullfile(root, 'Hes1 Data', 'interpmRNAData.csv'));  P = readmatrix(fullfile(root, 'Hes1 Data', 'interpHes1Data.csv'));
t = linspace(0, 15, numel(M))';  N = round(0.9*numel(t));  t = t(1:N);  M = M(1:N);  P = P(1:N);
Rs{2} = corrcoef(lib2(M, P, hillR(get_delayed(t, P, 0.25), 2.7, 9)));
% p53, six cells
Rc = zeros(6, 6, 6);
for c = 1:6
    A = readmatrix(fullfile(root, 'p53 Data', sprintf('p53_cell%d.csv', c)));  t = (0:0.05:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, 7), t, 'spline'), 0);  y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, 7), t, 'spline'), 0);
    Rc(:,:,c) = corrcoef(lib3(x, y, hillA(get_delayed(t, x, 1.0), 0.4, 4)));
end
Rs{3} = median(Rc, 3);  Rp53 = Rc;
% NF-kB, two cells
nm = {'tnf', 'il1b'};  Rc = zeros(6, 6, 2);
for c = 1:2
    [t, X] = nfkb_prep(fullfile(root, 'NF-kB Data', ['nfkb_' nm{c} '_raw.csv']));
    Rc(:,:,c) = corrcoef(lib3(X(:,1), X(:,2), hillA(get_delayed(t, X(:,1), 0.5), 0.4, 2)));
end
Rs{4} = median(Rc, 3);  Rnf = Rc;

%% --- CONSOLE --------------------------------------------------------------
names = {{'M','M^2','P','P^2','H'}, {'M','M^2','P','P^2','H'}, {'x','x^2','y','y^2','xy','H'}, {'x','x^2','y','y^2','xy','H'}};
ttl = {'synthetic Hes1 (n = 9)', 'Hes1 data', 'p53 data (median, 6 cells)', 'NF-\kappaB data (median, 2 cells)'};
for k = 1:4
    fprintf('\n%s\n%8s', strrep(ttl{k}, '\kappa', 'k'), '');  fprintf('%8s', names{k}{:});  fprintf('\n');
    for i = 1:size(Rs{k}, 1), fprintf('%8s', names{k}{i});  fprintf('%8.2f', Rs{k}(i,:));  fprintf('\n'); end
end
fprintf('\nCorrelation of the Hill column with x (undelayed regulator) and y, per cell\n');
for c = 1:6, fprintf('  p53 cell %d: corr(H, x) = %+.2f, corr(H, y) = %+.2f\n', c, Rp53(6,1,c), Rp53(6,3,c)); end
for c = 1:2, fprintf('  NF-kB %-5s: corr(H, x) = %+.2f, corr(H, y) = %+.2f\n', nm{c}, Rnf(6,1,c), Rnf(6,3,c)); end
fprintf('  Hes1: corr(H, P) synthetic %+.2f, data %+.2f; corr(H, M) synthetic %+.2f, data %+.2f\n', ...
        Rs{1}(5,3), Rs{2}(5,3), Rs{1}(5,1), Rs{2}(5,1));

%% --- FIGURE ---------------------------------------------------------------
fig = figure('Color', 'w', 'Position', [60 60 1200 1080], 'Name', 'library_correlation');
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:4
    ax = nexttile(tl);  R = Rs{k};  n = size(R, 1);
    imagesc(ax, R);  clim(ax, [-1 1]);  colormap(ax, diverging_colormap());  axis(ax, 'square');
    for i = 1:n
        for j = 1:n
            text(ax, j, i, sprintf('%.2f', R(i,j)), 'HorizontalAlignment', 'center', 'FontSize', 13, ...
                 'Color', [0 0 0] + (abs(R(i,j)) > 0.75));
        end
    end
    set(ax, 'XTick', 1:n, 'XTickLabel', names{k}, 'YTick', 1:n, 'YTickLabel', names{k}, 'TickLength', [0 0]);
    title(ax, ttl{k}, 'FontWeight', 'normal');
end
cb = colorbar(ax);  cb.Layout.Tile = 'east';  cb.Label.String = 'Pearson correlation';
set(findall(fig, '-property', 'FontSize', '-not', 'Type', 'text'), 'FontSize', 18);

%% =========================================================================
function [tg, X] = hes1_twin(a, b, c, d, K0, n, tau, T)
    % noise-free synthetic Hes1, generator of hes1_twin_benchmark.m (40 h burn-in, whole periods)
    T_burn = 40;  h = 0.0025;  Tf = T_burn + T + 10;  N = round(Tf/h) + 1;  t = (0:N-1)'*h - T_burn;  L = round(tau/h);
    M = zeros(N,1);  P = M;  M(1) = 0.7;  P(1) = 1.0;
    for k = 2:N
        if k-1-L >= 1, Pd = P(k-1-L); else, Pd = P(1); end
        M(k) = M(k-1) + h*(-a*M(k-1) + b/(1 + (Pd/K0)^n));  P(k) = P(k-1) + h*(c*M(k-1) - d*P(k-1));
    end
    w = t >= 0;  u = M(w) - mean(M(w));  tw = t(w);  up = tw(find(u(1:end-1) < 0 & u(2:end) >= 0));
    T = round(floor(T/mean(diff(up)))*mean(diff(up))/0.05)*0.05;
    tg = (0:0.05:T)';  X = [interp1(t, M, tg), interp1(t, P, tg)];
end

function [t, X] = nfkb_prep(fn)
    % as nfkb_data_comparisons.m: 5-min grid, first spike dropped, smoothed, min-max normalized
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);  tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    [~, ip] = max(x(tm < 100));  [~, i1] = min(x(ip:ip+30));  i0 = ip + i1 - 1;
    tm = tm(i0:end) - tm(i0);  x = sgolayfilt(x(i0:end), 3, 7);  y = sgolayfilt(y(i0:end), 3, 7);
    x = (x - min(x)) / (max(x) - min(x));  y = (y - min(y)) / (max(y) - min(y));
    th = tm / 60;  t = (0:0.02:th(end))';  X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
end
