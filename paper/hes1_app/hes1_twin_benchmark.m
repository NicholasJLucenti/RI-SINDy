%% Synthetic Hes1 benchmark: every method against a known truth (Fig 8)
% dM/dt = -a*M + b/(1 + (P(t - tau)/K0)^n),   dP/dt = c*M - d*P
% 40 h burn-in dropped, whole limit-cycle periods in 12 h, samples every ~0.5 h plus noise.
% Part 1: noise grid, both truths. Part 2: a decoy Hill term added to the protein equation.

clear; close all; clc;
thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(thisDir, '..', '..', 'src')));
addpath(fullfile(thisDir, '..', '..', 'paper', 'shared'));

%% Settings
rng(42);                                % noise, bootstraps, SR3 restarts
noise_list = [0 0.02 0.05 0.10];        % x SD of each clean series
n_rep      = 20;
f_prior    = 0.9;                       % decay bound = f_prior x true decay rate
dt = 0.05;  dt_sample = 0.5;  T_obs = 12;  lambda = 0.05;  T_sim = 120;  osc_frac = 0.2;
ri_opts = struct('eta_pin', 0.4, 'eta_weight', 0.4, 'eta_drain', 0, ...
                 'n_iter', 60, 'w_threshold', 1e2, 'prior', 'SpikeSlab');
K_check = 100;
sr3 = struct('start', [1.5 4], 'p_lb', [0.5 1], 'p_ub', [10 20]);

% a = d = 1.8 /h (half-life 23 min), K0 = 2.7, tau = 0.3 h
truths = struct('n', {9, 6}, 'b', {10, 20}, 'c', {2, 4}, 'label', {'n = 9, b = 10', 'n = 6, b = 20'});
a = 1.8;  d = 1.8;  K0 = 2.7;  tau = 0.30;

reg_col   = [6, 0];  dvar = 2;
libfun_kn = @(m, p, dd, k0, n) [ones(size(m)), m, m.^2, p, p.^2, 1 ./ (1 + (max(dd, 0)/k0).^n)];
labels = {'RI-SINDy', 'LS-Hill ablation', 'Bounded SINDy', 'Hill removed', 'Ensemble-SINDy', ...
          'Nullcline-SINDy', 'SR3, searched', 'SR3, fixed', 'Traditional SINDy'};
n_m = numel(labels);  nL = numel(noise_list);  nT = numel(truths);
fields = {'exact', 'found', 'spur', 'cerr', 'herr', 'rel', 'rmseM', 'rmseP', 'lvlP', 'ampM', 'ampP', 'sust'};
for k = 1:numel(fields), Q.(fields{k}) = nan(nT, nL, n_m, n_rep); end
cover = nan(nT, nL, n_rep, 4);

%% Part 1: noise grid
% parfor with one substream per realization, so the run is reproducible
lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
ub = {[0, -f_prior*a, 0, 0, 0], [0, inf, inf, -f_prior*d, 0]};
for it = 1:nT
    tr = truths(it);
    Xi_true = zeros(6, 2);  Xi_true([2 6], 1) = [-a; tr.b];  Xi_true([2 4], 2) = [tr.c; -d];
    for l = 1:nL
        nr = n_rep;  if noise_list(l) == 0, nr = 1; end
        res = nan(n_m, numel(fields), nr);  cov_r = nan(nr, 4);  nz = noise_list(l);
        parfor r = 1:nr
            rs = RandStream('Threefry', 'Seed', 42);  rs.Substream = 1000*(10*it + l) + r;  RandStream.setGlobalStream(rs);
            [tg, X, dXdt, Xc] = make_twin(a, tr.b, tr.c, d, K0, tr.n, tau, T_obs, dt_sample, dt, nz);
            R = fit_all_methods(tg, X, dXdt, libfun_kn, dvar, tau, K0, tr.n, lb, ub, reg_col, ...
                                lambda, ri_opts, K_check, sr3, true(1, n_m));
            rr = nan(n_m, numel(fields));
            for m = 1:n_m
                if ~R.ok(m), rr(m, [1 12]) = 0;  continue; end   % not converged counts as a failure
                Xi = R.Xi{m};  lib = @(u, v, w) libfun_kn(u, v, w, R.k0(m), R.n(m));
                s = score_model(simulate(Xi, lib, tg, X, dvar, tau, dt, T_sim, R.off(m,:)), Xc, dt, osc_frac);
                st = Xi_true ~= 0;  si = Xi ~= 0;
                rr(m,:) = [isequal(si, st), nnz(si & st), nnz(si & ~st), 100*norm(Xi - Xi_true, 'fro') / norm(Xi_true, 'fro'), ...
                           100*(Xi(6,1) - tr.b) / tr.b, s.rel_sys, s.rmse(1), s.rmse(2), s.level(2), s.amp(1), s.amp(2), s.sustained];
            end
            res(:,:,r) = rr;
            % coverage of the 95% credible intervals
            Th = libfun_kn(X(:,1), X(:,2), get_delayed(tg, X(:,2), tau), K0, tr.n);
            [Xr, Vr, okr] = fit_risindy(Th, dXdt, lb, ub, reg_col, 'drift', ri_opts, 0);
            cv = nan(1, 4);
            if okr
                idx = [2 1; 6 1; 2 2; 4 2];
                for q = 1:4
                    cv(q) = abs(Xr(idx(q,1), idx(q,2)) - Xi_true(idx(q,1), idx(q,2))) <= 1.96*sqrt(Vr(idx(q,1), idx(q,2)));
                end
            end
            cov_r(r,:) = cv;
        end
        for k = 1:numel(fields), Q.(fields{k})(it,l,:,1:nr) = reshape(res(:,k,:), 1, 1, n_m, nr); end
        cover(it,l,1:nr,:) = reshape(cov_r, 1, 1, nr, 4);
        fprintf('%s, noise %.0f%% done\n', tr.label, 100*noise_list(l));
    end
end

%% Part 2: decoy Hill term in the protein equation
tr = truths(1);
dec = struct('surv', nan(nL, 3, n_rep), 'coef', nan(nL, 3, n_rep), 'exact', nan(nL, 3, n_rep));
dec_labels = {'RI-SINDy', 'Bounded SINDy', 'Traditional SINDy'};
for l = 1:nL
    for r = 1:n_rep
        if noise_list(l) == 0 && r > 1, break; end
        [tg, X, dXdt] = make_twin(a, tr.b, tr.c, d, K0, tr.n, tau, T_obs, dt_sample, dt, noise_list(l));
        k0d = median(X(:,1));                                           % decoy: Hill activation of P by M(t - tau)
        Md  = max(get_delayed(tg, X(:,1), tau), 0);
        Th  = [libfun_kn(X(:,1), X(:,2), get_delayed(tg, X(:,2), tau), K0, tr.n), Md.^4 ./ (k0d^4 + Md.^4)];
        st  = false(7, 2);  st([2 6], 1) = true;  st([2 4], 2) = true;
        lb = {[0, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf]};
        ub = {[0, -f_prior*a, 0, 0, 0], [0, inf, inf, -f_prior*d, 0]};
        XiD = cell(1, 3);
        Xi = fit_risindy(Th, dXdt, lb, ub, [6, 7], 'drift', ri_opts, 0);  Xi(abs(Xi) < lambda) = 0;  XiD{1} = Xi;
        Xi = zeros(7, 2);
        Xi(:,1) = stlsq_bounded(Th, dXdt(:,1), [lb{1}, 0, 0], [ub{1}, inf, 0], lambda, 6);
        Xi(:,2) = stlsq_bounded(Th, dXdt(:,2), [lb{2}, 0, 0], [ub{2}, 0, inf], lambda, []);  XiD{2} = Xi;
        Xi = zeros(7, 2);
        for v = 1:2, Xi(:,v) = stlsq_bounded(Th, dXdt(:,v), -inf(1,7), inf(1,7), lambda, []); end
        XiD{3} = Xi;
        for q = 1:3
            dec.surv(l,q,r)  = XiD{q}(7,2) ~= 0;
            dec.coef(l,q,r)  = XiD{q}(7,2);
            dec.exact(l,q,r) = isequal(XiD{q} ~= 0, st);
        end
    end
end

%% Results
ms = @(v) sprintf('%.2f+/-%.2f', mean(v(:), 'omitnan'), std(v(:), 'omitnan'));
pc = @(v) sprintf('%.0f%%', 100*mean(v(:), 'omitnan'));
for it = 1:nT
    fprintf('\n=====================================================================================\n');
    fprintf(' Truth %s: dM/dt = -%.1f M + %g Hill(P(t-%.1f)),  dP/dt = %g M - %.1f P\n', truths(it).label, a, truths(it).b, tau, truths(it).c, d);
    fprintf(' %d realizations per noise level; decay prior f = %.1f; lambda = %.2f\n', n_rep, f_prior, lambda);
    fprintf('=====================================================================================\n');
    fprintf('%-18s %6s %7s %6s %11s %13s %14s %12s %12s %12s %12s %12s %7s\n', 'method', 'noise', 'exact', 'found', 'spurious', ...
            'coef err %', 'Hill err %', 'rel L2 sys', 'RMSE M', 'RMSE P', '|level P|', 'amp P', 'sust.');
    for m = 1:n_m
        for l = 1:nL
            g = @(f) squeeze(Q.(f)(it,l,m,:));
            fprintf('%-18s %5.0f%% %7s %6.2f %11s %13s %14s %12s %12s %12s %12s %12s %7s\n', labels{m}, 100*noise_list(l), ...
                    pc(g('exact')), mean(g('found'), 'omitnan'), ms(g('spur')), ms(g('cerr')), ms(g('herr')), ...
                    ms(g('rel')), ms(g('rmseM')), ms(g('rmseP')), ms(abs(g('lvlP'))), ms(g('ampP')), pc(g('sust')));
        end
    end
    fprintf('(exact: both equations have exactly the true terms; found: of %d true terms; rel L2 sys: both\n', 4);
    fprintf(' variables stacked, free-running model vs noise-free truth on 0-%g h; Hill err: signed, %% of b)\n', T_obs);
    fprintf('\nRI-SINDy 95%% credible-interval coverage (true value inside), by noise level:\n');
    fprintf('%8s %10s %10s %10s %10s\n', 'noise', 'mRNA: M', 'mRNA: Hill', 'prot: M', 'prot: P');
    for l = 1:nL
        fprintf('%7.0f%% %10s %10s %10s %10s\n', 100*noise_list(l), pc(cover(it,l,:,1)), pc(cover(it,l,:,2)), ...
                pc(cover(it,l,:,3)), pc(cover(it,l,:,4)));
    end
end

fprintf('\n=== Decoy Hill activation of protein by M(t - tau), truth %s ===\n', truths(1).label);
fprintf('%-18s %6s %16s %18s %16s\n', 'method', 'noise', 'decoy survives', 'decoy coefficient', 'exact structure');
for q = 1:3
    for l = 1:nL
        fprintf('%-18s %5.0f%% %16s %18s %16s\n', dec_labels{q}, 100*noise_list(l), pc(dec.surv(l,q,:)), ...
                ms(dec.coef(l,q,:)), pc(dec.exact(l,q,:)));
    end
end

%% Figure
show = [1 2 3 5 6 7 8 9];  mk = {'o', 'o', 's', '^', 'v', 'd', '<', 'x'};
grey = [0 0 0 0.15 0.3 0.45 0.55 0.65];
pn = {'exact', 'exact structure (%)', 100, [-3 103];
      'cerr',  'coefficient error (%)', 1, [0 100];
      'spur',  'spurious terms', 1, [0 8];
      'rel',   'relative L2 error', 1, [0 1.2];
      'ampM',  'mRNA amplitude ratio', 1, [0 2];
      'ampP',  'protein amplitude ratio', 1, [0 2]};
for it = 1:nT
    fig = figure('Color', 'w', 'Position', [60 60 1200 820]);
    tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for q = 1:6
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        h = gobjects(1, numel(show));
        for j = numel(show):-1:1
            v = squeeze(mean(Q.(pn{q,1})(it,:,show(j),:), 4, 'omitnan')) * pn{q,3};
            ls = '-';
            if j == 1,     col = [0 0.35 0.75];   lw = 2.6;  ms = 9;  fc = col;
            elseif j == 2, col = [0.45 0.7 1.0];  lw = 2.0;  ms = 7;  fc = 'w';  ls = '--';
            else,          col = grey(j)*[1 1 1];  lw = 1.3;  ms = 7;  fc = 'w';  end
            h(j) = plot(ax, 100*noise_list, v, ls, 'Marker', mk{j}, 'Color', col, 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', fc);
        end
        ylabel(ax, pn{q,2});  ylim(ax, pn{q,4});  xticks(ax, 100*noise_list);  xlim(ax, [-0.5 10.5]);
        if q > 3, xlabel(ax, 'noise (% of SD)'); end
    end
    lg = legend(h, labels(show), 'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off');
    lg.Layout.Tile = 'south';
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
end
