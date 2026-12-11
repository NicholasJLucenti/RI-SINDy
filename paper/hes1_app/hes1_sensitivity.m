%% Synthetic Hes1: sensitivity to every assumed setting (Fig S2, Table S1)
% dM/dt = -a*M + b/(1 + (P(t - tau)/K0)^n),   dP/dt = c*M - d*P
% Truth n = 9, b = 10, c = 2, a = d = 1.8, K0 = 2.7, tau = 0.3, as in hes1_twin_benchmark.m.
% Sweeps: (A) assumed K0 x n, (B) lambda x eta, (C) lambda x decay-prior factor f, (D) sparsity prior.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));

%% Settings
rng(42);                                % noise realizations
n_rep = 10;  n_rep_C = 20;
dt = 0.05;  dt_sample = 0.5;  T_obs = 12;  lambda = 0.05;  f_prior = 0.9;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
a = 1.8;  d = 1.8;  K0 = 2.7;  tau = 0.30;
truths = struct('n', {9, 6}, 'b', {10, 20}, 'c', {2, 4}, 'label', {'n = 9, b = 10', 'n = 6, b = 20'});

k0_list    = [1.5 2 2.7 3.5 4.5 6];
n_list     = [2 4 6 9 12 16];
lam_list   = [0.01 0.02 0.05 0.1 0.2 0.5];
eta_list   = [0.1 0.2 0.4 0.6 0.8 1.0];
lamC_list  = [0.02 0.05 0.1 0.2 0.5];
f_list     = [0.8 0.9 0.96 1.0 1.1];
prior_list = {'SpikeSlab', 'Laplace', 'Horseshoe'};

reg_col   = [6, 0];  dvar = 2;
libfun_kn = @(m, p, dd, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(dd, 0)/k0).^n)];
bounds    = @(f) deal({[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]}, ...
                      {[0, -f*a, 0, 0, 0], [0, inf, inf, -f*d, 0]});
labels = {'RI-SINDy', 'Bounded SINDy'};

%% Data: the same realizations for every setting of a sweep
mk_set = @(tr, noise, nr) arrayfun(@(r) wrap_twin(a, tr.b, tr.c, d, K0, tr.n, tau, T_obs, dt_sample, dt, noise), ...
                                    1:nr, 'UniformOutput', false);
D5  = mk_set(truths(1), 0.05, n_rep);
D10 = {mk_set(truths(1), 0.10, n_rep_C), mk_set(truths(2), 0.10, n_rep_C)};
true_of = @(tr) [0 0; -a tr.c; 0 0; 0 -d; 0 0; tr.b 0];

%% (A) assumed K0 x n
[lb, ub] = bounds(f_prior);
A = struct('ex', zeros(numel(n_list), numel(k0_list), 2), 'rel', nan(numel(n_list), numel(k0_list), 2, n_rep), 'ok', zeros(numel(n_list), numel(k0_list)));
for i = 1:numel(n_list)
    for j = 1:numel(k0_list)
        for r = 1:n_rep
            s = fit_score(D5{r}, k0_list(j), n_list(i), lambda, ri_opts, K_check, lb, ub, libfun_kn, reg_col, ...
                          dvar, tau, dt, T_sim, osc_frac, true_of(truths(1)));
            A.ex(i,j,:)  = A.ex(i,j,:)  + reshape(s.ex_m, 1, 1, 2) / n_rep;
            A.rel(i,j,:,r) = reshape(s.rel, 1, 1, 2);  A.ok(i,j) = A.ok(i,j) + s.ok / n_rep;
        end
    end
end
A.rel = mean(A.rel, 4, 'omitnan');     % errors over converged fits only
fprintf('sweep A done\n');

%% (B) lambda x eta
B = struct('ex', zeros(numel(eta_list), numel(lam_list)), 'rel', nan(numel(eta_list), numel(lam_list), n_rep), 'ok', zeros(numel(eta_list), numel(lam_list)), ...
           'exS', zeros(1, numel(lam_list)), 'relS', zeros(1, numel(lam_list)));
for i = 1:numel(eta_list)
    o = ri_opts;  o.eta_pin = eta_list(i);
    for j = 1:numel(lam_list)
        for r = 1:n_rep
            s = fit_score(D5{r}, K0, truths(1).n, lam_list(j), o, K_check, lb, ub, libfun_kn, reg_col, ...
                          dvar, tau, dt, T_sim, osc_frac, true_of(truths(1)));
            B.ex(i,j)  = B.ex(i,j)  + s.ex_both(1) / n_rep;
            B.rel(i,j,r) = s.rel(1);  B.ok(i,j) = B.ok(i,j) + s.ok / n_rep;
            if i == 1, B.exS(j) = B.exS(j) + s.ex_both(2) / n_rep;  B.relS(j) = B.relS(j) + s.rel(2) / n_rep; end
        end
    end
end
B.rel = mean(B.rel, 3, 'omitnan');
fprintf('sweep B done\n');

%% (C) lambda x decay-prior factor f, 10% noise, both truths
C = struct('ex', zeros(numel(f_list), numel(lamC_list), 2, 2), 'herr', nan(numel(f_list), numel(lamC_list), 2, 2, n_rep_C));
for it = 1:2
    for i = 1:numel(f_list)
        [lbf, ubf] = bounds(f_list(i));
        for j = 1:numel(lamC_list)
            for r = 1:n_rep_C
                s = fit_score(D10{it}{r}, K0, truths(it).n, lamC_list(j), ri_opts, K_check, lbf, ubf, libfun_kn, ...
                              reg_col, dvar, tau, dt, 0, osc_frac, true_of(truths(it)));
                C.ex(i,j,:,it)   = C.ex(i,j,:,it)   + reshape(s.ex_m, 1, 1, 2) / n_rep_C;
                C.herr(i,j,:,it,r) = reshape(abs(s.herr), 1, 1, 2);
            end
        end
    end
end
C.herr = mean(C.herr, 5, 'omitnan');
fprintf('sweep C done\n');

%% (D) sparsity prior
Dp = nan(numel(prior_list), 5, n_rep);  % exact both, exact mRNA, |Hill err| %, rel L2, converged
for q = 1:numel(prior_list)
    o = rmfield(ri_opts, 'prior');  o.prior = prior_list{q};
    for r = 1:n_rep
        s = fit_score(D5{r}, K0, truths(1).n, lambda, o, K_check, lb, ub, libfun_kn, reg_col, ...
                      dvar, tau, dt, T_sim, osc_frac, true_of(truths(1)));
        Dp(q,:,r) = [s.ex_both(1), s.ex_m(1), abs(s.herr(1)), s.rel(1), s.ok];
    end
end

Dp = mean(Dp, 3, 'omitnan');

%% Results
show = @(name, Mx, rl, cl, fmt) fprintf('\n%s   (rows %s, columns %s)\n%s', name, rl{1}, cl{1}, ...
        [sprintf('%8s', ''), sprintf('%8.2f', cl{2}), newline, ...
         sprintf(['%8.2f' repmat(fmt, 1, numel(cl{2})) '\n'], [rl{2}(:), Mx]')]);
for m = 1:2
    show(sprintf('(A) %s: mRNA eq exactly {M, Hill} (%%)', labels{m}), 100*A.ex(:,:,m), {'n', n_list}, {'K0', k0_list}, '%8.0f');
    show(sprintf('(A) %s: rel L2 vs truth', labels{m}), A.rel(:,:,m), {'n', n_list}, {'K0', k0_list}, '%8.2f');
end
show('(A) RI-SINDy: fits passing the convergence check (%)', 100*A.ok, {'n', n_list}, {'K0', k0_list}, '%8.0f');
show('(B) RI-SINDy: both equations exact (%)', 100*B.ex, {'eta', eta_list}, {'lambda', lam_list}, '%8.0f');
show('(B) RI-SINDy: fits passing the convergence check (%)', 100*B.ok, {'eta', eta_list}, {'lambda', lam_list}, '%8.0f');
show('(B) RI-SINDy: rel L2 vs truth', B.rel, {'eta', eta_list}, {'lambda', lam_list}, '%8.2f');
fprintf('\n(B) Bounded SINDy vs lambda %s: both exact (%%) %s, rel L2 %s\n', mat2str(lam_list), ...
        mat2str(round(100*B.exS)), mat2str(B.relS, 2));
for it = 1:2
    for m = 1:2
        show(sprintf('(C) %s, %s: mRNA eq exactly {M, Hill} (%%), 10%% noise', labels{m}, truths(it).label), ...
             100*C.ex(:,:,m,it), {'f', f_list}, {'lambda', lamC_list}, '%8.0f');
        show(sprintf('(C) %s, %s: |Hill coefficient error| (%%)', labels{m}, truths(it).label), ...
             C.herr(:,:,m,it), {'f', f_list}, {'lambda', lamC_list}, '%8.1f');
    end
end
fprintf('\n(D) RI-SINDy, sparsity prior, 5%% noise, %d realizations\n', n_rep);
fprintf('%-10s %14s %14s %16s %10s %11s\n', 'prior', 'both exact', 'mRNA exact', '|Hill err| (%)', 'rel L2', 'converged');
for q = 1:numel(prior_list)
    fprintf('%-10s %13.0f%% %13.0f%% %16.1f %10.3f %10.0f%%\n', prior_list{q}, 100*Dp(q,1), 100*Dp(q,2), Dp(q,3), Dp(q,4), 100*Dp(q,5));
end

%% Figures
edges = @(v) [v(1) - (v(2)-v(1))/2, (v(1:end-1) + v(2:end))/2, v(end) + (v(end)-v(end-1))/2];
ledges = @(v) exp(edges(log(v)));
pad = @(z) [z, z(:,end); z(end,:), z(end,end)];
% (A) wrong Hill parameters (white star: truth)
[XX, YY] = meshgrid(edges(k0_list), edges(n_list));
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:2
    for m = 1:2
        ax = nexttile(tl);
        if r == 1, pcolor(ax, XX, YY, pad(100*A.ex(:,:,m)));  clim(ax, [0 100]);  cl = 'mRNA eq exact (%)';
        else,      pcolor(ax, XX, YY, pad(A.rel(:,:,m)));     clim(ax, [0 1]);    cl = 'relative L2 error'; end
        cb = colorbar(ax);  cb.Label.String = cl;  hold(ax, 'on');  plot(ax, K0, 9, 'w*', 'MarkerSize', 14, 'LineWidth', 1.5);
        set(ax, 'XTick', k0_list(1:2:end), 'YTick', n_list, 'Layer', 'top');
        xlabel(ax, 'assumed K_0');  ylabel(ax, 'assumed n');
        if r == 1, title(ax, labels{m}, 'FontWeight', 'normal'); end
    end
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

% (B) threshold x relaxation factor
[XX, YY] = meshgrid(ledges(lam_list), edges(eta_list));
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);  pcolor(ax, XX, YY, pad(100*B.ex));  clim(ax, [0 100]);  cb = colorbar(ax);  cb.Label.String = 'both eqs exact (%)';
set(ax, 'XScale', 'log', 'XTick', lam_list(1:2:end), 'YTick', eta_list(2:end), 'Layer', 'top');
xlabel(ax, '\lambda');  ylabel(ax, '\eta');  title(ax, 'RI-SINDy', 'FontWeight', 'normal');
ax = nexttile(tl);  pcolor(ax, XX, YY, pad(B.rel));  clim(ax, [0 1]);  cb = colorbar(ax);  cb.Label.String = 'relative L2 error';
set(ax, 'XScale', 'log', 'XTick', lam_list(1:2:end), 'YTick', eta_list(2:end), 'Layer', 'top');
xlabel(ax, '\lambda');  ylabel(ax, '\eta');  title(ax, 'RI-SINDy', 'FontWeight', 'normal');
ax = nexttile(tl, [1 2]);
yyaxis(ax, 'left');  semilogx(ax, lam_list, 100*B.exS, '-s', 'LineWidth', 1.8, 'MarkerSize', 8);  ylabel(ax, 'both eqs exact (%)');  ylim(ax, [0 100]);
yyaxis(ax, 'right');  semilogx(ax, lam_list, B.relS, '--o', 'LineWidth', 1.8, 'MarkerSize', 8);  ylabel(ax, 'relative L2 error');
set(ax, 'XTick', lam_list);  xlim(ax, [0.8*lam_list(1), 1.25*lam_list(end)]);  xlabel(ax, '\lambda');  title(ax, 'Bounded SINDy (no \eta)', 'FontWeight', 'normal');  box(ax, 'on');
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

% (C) threshold x decay-prior factor; rows: truths
[XX, YY] = meshgrid(ledges(lamC_list), edges(f_list));
fig = figure('Color', 'w', 'Position', [80 80 1200 950]);
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for it = 1:2
    for m = 1:2
        ax = nexttile(tl);
        pcolor(ax, XX, YY, pad(100*C.ex(:,:,m,it)));  clim(ax, [0 100]);  cb = colorbar(ax);  cb.Label.String = 'mRNA eq exact (%)';
        set(ax, 'XScale', 'log', 'XTick', lamC_list([1 3 5]), 'YTick', f_list(f_list ~= 0.96), 'Layer', 'top');
        xlabel(ax, '\lambda');  ylabel(ax, 'decay-prior factor f');
        title(ax, sprintf('%s, n = %d', labels{m}, truths(it).n), 'FontWeight', 'normal');
    end
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function s = fit_score(Dr, k0, n, lam, opts, K_check, lb, ub, libfun_kn, reg_col, dvar, tau, dt, T_sim, osc_frac, Xi_true)
    Th = libfun_kn(Dr.X(:,1), Dr.X(:,2), get_delayed(Dr.t, Dr.X(:,2), tau), k0, n);
    [Xr, ~, ok] = fit_risindy(Th, Dr.dXdt, lb, ub, reg_col, 'drift', opts, K_check);
    Xr(abs(Xr) < lam) = 0;
    XS = zeros(6, 2);
    XS(:,1) = stlsq_bounded(Th, Dr.dXdt(:,1), [lb{1}, 0], [ub{1}, inf], lam, 6);
    XS(:,2) = stlsq_bounded(Th, Dr.dXdt(:,2), [lb{2}, 0], [ub{2}, 0],   lam, []);
    M = {Xr, XS};  okm = [ok, true];  st = Xi_true ~= 0;  s.ok = ok;
    s.ex_m = zeros(1, 2);  s.ex_both = zeros(1, 2);  s.herr = nan(1, 2);  s.rel = nan(1, 2);
    lib = @(u, v, w) libfun_kn(u, v, w, k0, n);
    for m = 1:2
        if ~okm(m), continue; end
        s.ex_m(m)    = isequal(M{m}(:,1) ~= 0, st(:,1));
        s.ex_both(m) = isequal(M{m} ~= 0, st);
        s.herr(m)    = 100*(M{m}(6,1) - Xi_true(6,1)) / Xi_true(6,1);
        if T_sim > 0
            sc = score_model(simulate(M{m}, lib, Dr.t, Dr.X, dvar, tau, dt, T_sim, [0 0]), Dr.Xc, dt, osc_frac);
            s.rel(m) = min(sc.rel_sys, 2);             % a diverged model scores 2
            if isnan(sc.rel_sys), s.rel(m) = 2; end
        end
    end
end

function Dr = wrap_twin(a, b, c, d, K0, n, tau, T, dt_sample, dt, noise)
    [Dr.t, Dr.X, Dr.dXdt, Dr.Xc] = make_twin(a, b, c, d, K0, n, tau, T, dt_sample, dt, noise);
end
