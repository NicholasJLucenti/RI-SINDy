%% p53-Mdm2 data: RI-SINDy and bounded SINDy fits (Table 2, Fig S1)
% dx/dt = terms of [1, x, x^2, y, y^2, x*y]
% dy/dt = terms of [1, x, x^2, y, y^2, x*y] + xi_R*H(x(t - tau)),   H(u) = u^n/(K0^n + u^n)
% x is p53 and y Mdm2, six cells digitized from Geva-Zatorsky et al. 2006 (Fig 1B).
% Both methods share the library and bounds; RI-SINDy sets xi_R by the drift balance.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));
addpath(fullfile(thisDir, '..', 'utils'));
dataDir = fullfile(thisDir, '..', '..', 'p53 Data');

%% Settings
n_cells     = 6;
dt          = 0.05;     % h
sg_window   = 7;        % Savitzky-Golay window on the 0.25 h grid
tau         = 1.0;      % h; delay of p53 -> Mdm2 activation
hill_k0     = 0.4;      % data are scaled to 0-1
hill_n      = 4;        % p53 binds DNA as a tetramer
t_half_mdm2 = 0.5;      % h
t_half_p53  = 0.5;      % h, at the mean Mdm2 level
lambda      = 0.05;     % |xi| below this counts as zero
T_sim       = 120;
osc_frac    = 0.2;      % sustained: late SD > osc_frac x data SD
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;          % converged if xi_R moves < 1% from K = 60 to 100

col_names = {'1','x','x^2','y','y^2','x*y','Hill'};
reg_col   = [0, 7];
hill      = @(d) max(d, 0).^hill_n ./ (hill_k0^hill_n + max(d, 0).^hill_n);
libfun    = @(x, y, d) [ones(size(x)), x, x.^2, y, y.^2, x.*y, hill(d)];
dvar      = 1;

labels = {'RI-SINDy', 'Bounded SINDy'};
Xi_all = zeros(7, 2, n_cells, 2);  sd_ri = zeros(7, 2, n_cells);
ok = true(n_cells, 2);  xiR_raw = zeros(n_cells, 1);  kappa = zeros(n_cells, 2);
S = cell(n_cells, 2);  Sd = cell(n_cells, 1);  sim = cell(n_cells, 2);  data = cell(n_cells, 1);
mode_T = nan(n_cells, 2);  mode_g = nan(n_cells, 2);  traces = cell(n_cells, 1);
iters = [1:10, 12:3:30, 35:5:K_check];

%% Fit every cell
for c = 1:n_cells
    A = readmatrix(fullfile(dataDir, sprintf('p53_cell%d.csv', c)));
    t = (0:dt:A(end,1))';
    x = max(interp1(A(:,1), sgolayfilt(A(:,2), 3, sg_window), t, 'spline'), 0);
    y = max(interp1(A(:,1), sgolayfilt(A(:,3), 3, sg_window), t, 'spline'), 0);
    dXdt  = [smooth_derivative(x, dt, 3, 11), smooth_derivative(y, dt, 3, 11)];
    Theta = libfun(x, y, get_delayed(t, x, tau));
    data{c} = struct('t', t, 'X', [x, y]);

    % bounds on [1, x, x^2, y, y^2, x*y]
    % p53: synthesis >= 0, other terms <= 0, x*y at least the p53 half-life at mean Mdm2
    % Mdm2: no constant, x, x^2 >= 0, y decays at least at the Mdm2 half-life
    lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
    ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_p53*mean(y))], [0, inf, inf, -log(2)/t_half_mdm2, 0, 0]};
    % the same bounds with the Hill column appended
    lbH = {[lb{1}, 0], [lb{2}, 0]};   ubH = {[ub{1}, 0], [ub{2}, inf]};

    % RI-SINDy
    [Xi, Xi_var, ok(c,1)] = fit_risindy(Theta, dXdt, lb, ub, reg_col, 'drift', ri_opts, K_check);
    xiR_raw(c) = -mean(Theta(:,1:6) * Xi(1:6,2)) / mean(Theta(:,7));   % before the sign bound
    Xi(abs(Xi) < lambda) = 0;
    Xi_all(:,:,c,1) = Xi;  sd_ri(:,:,c) = sqrt(Xi_var) .* (Xi ~= 0);

    % bounded SINDy
    Xi_all(:,1,c,2) = stlsq_bounded(Theta, dXdt(:,1), lbH{1}, ubH{1}, lambda, []);
    Xi_all(:,2,c,2) = stlsq_bounded(Theta, dXdt(:,2), lbH{2}, ubH{2}, lambda, 7);

    % conditioning with and without the Hill column
    ThN = Theta ./ vecnorm(Theta);
    kappa(c,:) = [cond(ThN(:,1:6)), cond(ThN)];

    % each model run on its own
    Sd{c} = score_model([x, y], [x, y], dt, osc_frac);
    for m = 1:2
        if ~ok(c,m), continue; end
        sim{c,m} = simulate(Xi_all(:,:,c,m), libfun, t, [x, y], dvar, tau, dt, T_sim, [0 0]);
        S{c,m}   = score_model(sim{c,m}, [x, y], dt, osc_frac);
        [mode_T(c,m), mode_g(c,m)] = linear_mode(Xi_all(:,:,c,m), libfun, dvar, tau, mean([x, y]));
    end

    % convergence trace of xi_R
    tr = zeros(size(iters));
    for k = 1:numel(iters)
        o = ri_opts;  o.n_iter = iters(k);
        Xk = fit_risindy(Theta, dXdt, lb, ub, reg_col, 'drift', o, 0);
        tr(k) = Xk(7,2);
    end
    traces{c} = tr;
    fprintf('cell %d fitted\n', c);
end

%% Results: identified equations
fprintf('\nRI-SINDy stopping rule: K_max = %d iterations; converged if xi_R changes by < 1%% between K = %d and K = %d.\n', ...
        ri_opts.n_iter, ri_opts.n_iter, K_check);
fprintf('Settings: tau = %.2f h, K0 = %.2f, n = %d, half-lives %.0f / %.0f min, lambda = %.2f, eta = %.1f, prior %s\n', ...
        tau, hill_k0, hill_n, 60*t_half_p53, 60*t_half_mdm2, lambda, ri_opts.eta_pin, ri_opts.prior);
for m = 1:2
    fprintf('\n=== %s: identified model per cell ===\n', labels{m});
    for c = 1:n_cells
        eq = {'', ''};
        for v = 1:2
            for k = 1:7
                if Xi_all(k,v,c,m) == 0, continue; end
                if m == 1
                    eq{v} = sprintf('%s %+.3f [%+.3f, %+.3f] %s', eq{v}, Xi_all(k,v,c,m), ...
                        Xi_all(k,v,c,m) - 1.96*sd_ri(k,v,c), Xi_all(k,v,c,m) + 1.96*sd_ri(k,v,c), col_names{k});
                else
                    eq{v} = sprintf('%s %+.3f %s', eq{v}, Xi_all(k,v,c,m), col_names{k});
                end
            end
        end
        note = '';
        if m == 1 && ~ok(c,1), note = '   [did not converge]'; end
        fprintf('cell %d  d(p53)/dt  =%s\n        d(Mdm2)/dt =%s%s\n', c, eq{1}, eq{2}, note);
    end
end
fprintf('\n(RI-SINDy brackets: 95%% credible interval, coefficient +/- 1.96 posterior SD)\n');

fprintf('\n=== Mdm2 equation across cells: mean +/- SD (cells where the term is nonzero) ===\n');
fprintf('%-6s %26s %26s\n', 'term', labels{:});
for k = 2:7
    s = cell(1, 2);
    for m = 1:2
        v = squeeze(Xi_all(k, 2, ok(:,m), m));
        s{m} = sprintf('%+.2f +/- %.2f  (%d/%d)', mean(v), std(v), nnz(v), numel(v));
    end
    fprintf('%-6s %26s %26s\n', col_names{k}, s{:});
end

fprintf('\nSign of xi_R before the bound xi_R >= 0: min %.3f, max %.3f over cells (bound active in %d cells)\n', ...
        min(xiR_raw), max(xiR_raw), sum(xiR_raw < 0));
fprintf('Library condition number (unit-norm columns), mean over cells: without Hill %.1f, with Hill %.1f (ratio %.1f)\n', ...
        mean(kappa(:,1)), mean(kappa(:,2)), mean(kappa(:,2)./kappa(:,1)));

%% Results: behaviour of the identified models
fprintf('\n=== Identified model run on its own from the first data point ===\n');
fprintf('%-6s %-14s %8s %8s %8s %8s %9s %8s %8s %8s %9s\n', 'cell', 'method', 'lvl p53', 'lvl Mdm2', ...
        'amp p53', 'amp Mdm2', 'sustained', 'period', 'lag', 'RMSE p53', 'x/cycle');
for c = 1:n_cells
    fprintf('%-6d %-14s %8s %8s %8s %8s %9s %8.1f %8.1f %8s %9s\n', c, 'data', '', '', '', '', '', Sd{c}.period, Sd{c}.lag, '', '');
    for m = 1:2
        if ~ok(c,m), fprintf('%-6s %-14s did not converge\n', '', labels{m}); continue; end
        s = S{c,m};
        fprintf('%-6s %-14s %+7.0f%% %+7.0f%% %8.2f %8.2f %9d %8.1f %8.1f %8.3f %9.2f\n', '', labels{m}, ...
                100*s.level(1), 100*s.level(2), s.amp(1), s.amp(2), s.sustained, s.period, s.lag, s.rmse(1), mode_g(c,m));
    end
end
fprintf('\n(lvl: mean of the model over the data window relative to the data mean; amp: model SD / data SD;\n');
fprintf(' sustained: SD over %d-%d h above %.1f x data SD; x/cycle: amplitude multiplier per cycle of the\n', T_sim/2, T_sim, osc_frac);
fprintf(' linearized model at its fixed point, < 1 damped, > 1 self-sustained)\n');

fprintf('\n=== Summary over cells (RI-SINDy: converged cells only) ===\n');
fprintf('%-38s %16s %16s\n', '', labels{:});
pick = @(m, f) cellfun(@(s) s.(f), S(ok(:,m), m), 'UniformOutput', false);
summ = @(m, f, j) cellfun(@(v) v(j), pick(m, f));
ms   = @(v) sprintf('%.2f +/- %.2f', mean(v, 'omitnan'), std(v, 'omitnan'));
fprintf('%-38s %16s %16s\n', 'Fits converged', sprintf('%d / %d', sum(ok(:,1)), n_cells), sprintf('%d / %d', sum(ok(:,2)), n_cells));
fprintf('%-38s %16s %16s\n', 'Cells with sustained oscillation', sprintf('%d / %d', sum(summ(1,'sustained',1)), n_cells), ...
        sprintf('%d / %d', sum(summ(2,'sustained',1)), n_cells));
fprintf('%-38s %16s %16s\n', '|mean level error| p53 (%)',  ms(100*abs(summ(1,'level',1))), ms(100*abs(summ(2,'level',1))));
fprintf('%-38s %16s %16s\n', '|mean level error| Mdm2 (%)', ms(100*abs(summ(1,'level',2))), ms(100*abs(summ(2,'level',2))));
fprintf('%-38s %16s %16s\n', 'Amplitude ratio p53',  ms(summ(1,'amp',1)), ms(summ(2,'amp',1)));
fprintf('%-38s %16s %16s\n', 'Amplitude ratio Mdm2', ms(summ(1,'amp',2)), ms(summ(2,'amp',2)));
fprintf('%-38s %16s %16s\n', 'Amplitude multiplier per cycle', ms(mode_g(ok(:,1),1)), ms(mode_g(ok(:,2),2)));
fprintf('%-38s %16s %16s\n', 'Period, sustained cells (h)', ms(summ(1,'period',1)), ms(summ(2,'period',1)));
fprintf('%-38s %16s %16s\n', 'Pointwise RMSE p53',  ms(summ(1,'rmse',1)), ms(summ(2,'rmse',1)));
fprintf('%-38s %16s %16s\n', 'Pointwise RMSE Mdm2', ms(summ(1,'rmse',2)), ms(summ(2,'rmse',2)));
fprintf('Data: period %s h, Mdm2 lag %s h\n', ms(cellfun(@(s) s.period, Sd)), ms(cellfun(@(s) s.lag, Sd)));

%% Figures: data and each identified model
n_mc = 100;  T_show = 48;  nS = round(T_show/dt) + 1;  band = cell(n_cells, 1);
for c = 1:n_cells
    if ~ok(c,1), continue; end
    draw_fn = @(Xs) first_rows(simulate(Xs, libfun, data{c}.t, data{c}.X, dvar, tau, dt, T_show, [0 0]), nS);
    [lo, hi] = mc_uq_propagate(draw_fn, Xi_all(:,:,c,1), sd_ri(:,:,c).^2, n_mc, 42 + c);
    band{c} = struct('lo', lo, 'hi', hi);
end
for m = 1:2
    fig = figure('Color', 'w', 'Position', [60 + 40*m, 60 + 40*m, 1200, 820]);
    tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for c = 1:n_cells
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        if m == 1 && ok(c,1)
            tb = (0:nS-1)'*dt;
            hb = [fill(ax, [tb; flipud(tb)], [band{c}.hi(:,1); flipud(band{c}.lo(:,1))], [0.1 0.6 0.2], 'FaceAlpha', 0.2, 'EdgeColor', 'none'), ...
                  fill(ax, [tb; flipud(tb)], [band{c}.hi(:,2); flipud(band{c}.lo(:,2))], [0.8 0.2 0.6], 'FaceAlpha', 0.2, 'EdgeColor', 'none')];
        end
        h = plot(ax, data{c}.t, data{c}.X(:,1), '-', data{c}.t, data{c}.X(:,2), '-', 'LineWidth', 1.8);
        h(1).Color = [0.1 0.6 0.2];  h(2).Color = [0.8 0.2 0.6];
        if ok(c,m)
            ts = (0:size(sim{c,m},1)-1)'*dt;
            g = plot(ax, ts, sim{c,m}(:,1), '--', ts, sim{c,m}(:,2), '--', 'LineWidth', 1.8);
            g(1).Color = [0.1 0.6 0.2];  g(2).Color = [0.8 0.2 0.6];  hl = [h; g];
        else
            text(ax, 24, 0.6, 'not converged', 'HorizontalAlignment', 'center', 'FontAngle', 'italic');
        end
        xlim(ax, [0 48]);  ylim(ax, [0 1.2]);  xticks(ax, 0:12:48);  title(ax, sprintf('cell %d', c), 'FontWeight', 'normal');
        if mod(c, 3) ~= 1, ax.YTickLabel = []; else, ylabel(ax, 'normalized level'); end
        if c <= 3, ax.XTickLabel = []; else, xlabel(ax, 'time (h)'); end
    end
    if m == 1
        lg = legend([hl; hb'], {'p53 data', 'Mdm2 data', 'p53 model', 'Mdm2 model', 'p53 90% band', 'Mdm2 90% band'}, ...
                    'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off');
    else
        lg = legend(hl, {'p53 data', 'Mdm2 data', 'p53 model', 'Mdm2 model'}, 'Orientation', 'horizontal', 'Box', 'off');
    end
    lg.Layout.Tile = 'south';
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
end

%% Figure: free-running p53
fig = figure('Color', 'w', 'Position', [80 80 1200 820]);
tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
colors = {[0 0.2 0.8], [0.85 0.25 0]};  hl = gobjects(1, 2);
for c = 1:n_cells
    ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
    for m = 1:2
        if ok(c,m), hl(m) = plot(ax, (0:size(sim{c,m},1)-1)'*dt, sim{c,m}(:,1), '-', 'Color', colors{m}, 'LineWidth', 1.5); end
    end
    xlim(ax, [0 T_sim]);  ylim(ax, [0 1]);  xticks(ax, 0:40:T_sim);  title(ax, sprintf('cell %d', c), 'FontWeight', 'normal');
    if mod(c, 3) ~= 1, ax.YTickLabel = []; else, ylabel(ax, 'p53 (model)'); end
    if c <= 3, ax.XTickLabel = []; else, xlabel(ax, 'time (h)'); end
end
lg = legend(hl, labels, 'Orientation', 'horizontal', 'Box', 'off');  lg.Layout.Tile = 'south';
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Figure: convergence of xi_R
fig = figure('Color', 'w', 'Position', [100 100 1200 500]);
ax = nexttile(tiledlayout(fig, 1, 1, 'Padding', 'compact'));  hold(ax, 'on');
for c = 1:n_cells
    plot(ax, iters, abs(traces{c} - traces{c}(end)) / max(abs(traces{c}(end)), 1e-12) + 1e-8, '-', 'LineWidth', 1.8);
end
set(ax, 'YScale', 'log');  xline(ax, ri_opts.n_iter, 'k--', 'LineWidth', 1.5);  yline(ax, 0.01, 'k:', 'LineWidth', 1.5);
xlabel(ax, 'iteration K');  ylabel(ax, 'relative change in \xi_R');  box(ax, 'on');
legend(ax, [arrayfun(@(c) sprintf('cell %d', c), 1:n_cells, 'UniformOutput', false), {'K_{max}', '1%'}], ...
       'Location', 'eastoutside', 'Box', 'off');
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
