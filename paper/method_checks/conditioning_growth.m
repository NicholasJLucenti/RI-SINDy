%% Condition number as Hill columns are added to the library (Fig 2)
% x' = a*R(z(t - tau)) - d*x,   y' = a*A(x) - d*y,   z' = a*A(y) - d*z
% A(u) = u^n/(K^n + u^n), R = 1 - A, a = d = 1, K = 0.5, n = 3. Whole periods after a burn-in,
% noise-free; monomials of (x, y, z) up to degree d_poly plus q Hill columns.
clear; clc;
a = 1;  d = 1;  K = 0.5;  n = 3;  h = 0.0025;  dirs = [-1 1 1];   % x <- z(t - tau) repressed, y <- x, z <- y
taus = [0.7 1.0 1.5 2.0 3.0];   % below 0.7 the cycle is near its Hopf point or absent
tau_mid = 2.0;          % delay used in the figure
q_l = 0:6;              % Hill columns added
deg_l = 1:3;
nt = numel(taus);  KA = nan(nt, numel(deg_l), numel(q_l));  amp = nan(nt,1);
for it = 1:nt
    [X, U] = trajectory(taus(it), a, d, K, n, h, dirs);
    if isempty(X), continue; end
    amp(it) = max((max(X) - min(X)) ./ mean(X));
    bank = hill_bank(U, K, n, dirs);
    for id = deg_l
        P = polyk(X, id);
        for iq = 1:numel(q_l), KA(it, id, iq) = kap([P, bank(:, 1:q_l(iq))]); end
    end
end
R = KA ./ KA(:, :, 1);                       % kappa / kappa_B
fprintf('kappa(poly + q Hill)/kappa(poly), three-gene loop, n = %d, whole periods, noise-free\n', n);
fprintf('%-5s %-6s %-4s |', 'tau', 'amp', 'deg');  fprintf(' q=%-7d', q_l(2:end));  fprintf('\n');
for it = find(~isnan(amp))'
    for id = deg_l
        fprintf('%-5.2f %-6.2f %-4d |', taus(it), amp(it), id);  fprintf(' %-9.3g', squeeze(R(it, id, 2:end)));  fprintf('\n');
    end
end
fprintf('\nabsolute kappa(poly + q Hill), unit-norm columns (q = 0 is kappa_B)\n%-5s %-4s |', 'tau', 'deg');  fprintf(' q=%-7d', q_l);  fprintf('\n');
for it = find(~isnan(amp))'
    for id = deg_l, fprintf('%-5.2f %-4d |', taus(it), id);  fprintf(' %-9.3g', squeeze(KA(it, id, :)));  fprintf('\n'); end
end

%% Figure
fig = figure('Color', 'w', 'Position', [60 200 1200 520]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
cd3 = [0.45 0.45 0.45; 0.15 0.35 0.75; 0.80 0.30 0.10];
im = find(taus == tau_mid);
Y = {R, KA};  ylab = {'\kappa / \kappa_B', '\kappa'};
for k = 1:2
    ax = nexttile(tl);  hold(ax, 'on');
    for id = deg_l, semilogy(ax, q_l, squeeze(Y{k}(im, id, :)), '-o', 'Color', cd3(id,:), 'LineWidth', 2, 'MarkerFaceColor', cd3(id,:)); end
    xline(ax, 3, ':k', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    set(ax, 'YScale', 'log', 'XTick', q_l, 'XLim', [0 6]);  grid(ax, 'on');  box(ax, 'on');
    xlabel(ax, 'Hill columns added, q');  ylabel(ax, ylab{k});
    if k == 1, legend(ax, compose('degree %d', deg_l), 'Location', 'northwest'); end
    title(ax, sprintf('(%c)', 'a' + k - 1), 'FontWeight', 'normal');
end
set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);

%% Local functions
function [X, U] = trajectory(tau, a, d, K, n, h, dirs)
    L = round(tau/h);  N = round(180/h) + 1;  S = zeros(N,3);  S(1,:) = [0.2 0.4 0.6];
    for k = 2:N
        s = S(k-1,:);  zd = S(max(k-1-L,1),3);
        S(k,:) = s + h*a*[hill(zd,K,n,dirs(1)), hill(s(1),K,n,dirs(2)), hill(s(2),K,n,dirs(3))] - h*d*s;
    end
    i0 = round(100/h) + 1;  x = S(i0:end,1);
    pk = find(x(2:end-1) > x(1:end-2) & x(2:end-1) >= x(3:end)) + 1;
    if numel(pk) < 3 || max(x) - min(x) < 1e-3, X = [];  U = [];  return; end   % no sustained oscillation
    idx = (i0 - 1 + (pk(1):pk(end)))';  idx = idx(1:20:end);          % whole periods, every 0.05
    X = S(idx,:);  U = [S(idx - L, 3), S(idx,1), S(idx,2)];          % regulator of each equation
end

function H = hill(u, k, m, s)
    u = max(u, 0);
    if s > 0, H = u.^m ./ (k^m + u.^m); else, H = 1 ./ (1 + (u/k).^m); end
end

function B = hill_bank(U, K, n, dirs)
    B = [];
    for v = {{1, 1, 1}, {2, 1, 1}, {1, 0.5, 1}, {0.5, 1, -1}}
        for j = 1:3, B = [B, hill(U(:,j), v{1}{1}*K, v{1}{2}*n, v{1}{3}*dirs(j))]; end %#ok<AGROW>
    end
end

function k = kap(A), A = A ./ vecnorm(A);  k = cond(A); end

function P = polyk(X, deg)
    x = X(:,1); y = X(:,2); z = X(:,3);  o = ones(size(x));
    P = [o, x, y, z];
    if deg >= 2, P = [P, x.^2, x.*y, x.*z, y.^2, y.*z, z.^2]; end
    if deg >= 3, P = [P, x.^3, x.^2.*y, x.^2.*z, x.*y.^2, x.*y.*z, x.*z.^2, y.^3, y.^2.*z, y.*z.^2, z.^3]; end
end
