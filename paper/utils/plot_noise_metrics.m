function fig = plot_noise_metrics(noise_list, P, labels)
% PLOT_NOISE_METRICS  Every method against added noise, in the style of
% Fig 5 (RI-SINDy blue and on top, baselines graded greys), 2 x 3 panels.
%
%   fig = PLOT_NOISE_METRICS(noise_list, P, labels)
%
% noise_list  1 x nL noise levels (fraction of SD)
% P           1 x 6 struct array, one per panel, fields
%               val   [nL x n_m] mean (or rate in %)
%               sd    [nL x n_m] standard deviation over fits, [] for none
%               ylab  y-axis label
%               ylim  [lo hi]
% labels      1 x n_m method names (method 1 = RI-SINDy)

    n_m = numel(labels);  mk = {'-o', '--s', '-^', ':x', '-.d', '--v', ':>', '-<', '--p'};
    grey = [0 0 0.12 0.24 0.36 0.46 0.56 0.66 0.74];
    dx = 0.12 * ((1:n_m) - (n_m+1)/2);               % small horizontal offset so error bars do not overlap
    fig = figure('Color', 'w', 'Position', [60 60 1200 820]);
    tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for q = 1:numel(P)
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');  h = gobjects(1, n_m);
        for m = n_m:-1:1                              % RI-SINDy drawn last, on top
            if m == 1, col = [0 0.35 0.75];  lw = 2.6;  ms = 9;  fc = col;
            else,      col = grey(m)*[1 1 1];  lw = 1.3;  ms = 7;  fc = 'w';  end
            x = 100*noise_list + dx(m);
            if ~isempty(P(q).sd)
                errorbar(ax, x, P(q).val(:,m), P(q).sd(:,m), 'LineStyle', 'none', 'Color', col, 'LineWidth', 1, 'CapSize', 3, ...
                         'HandleVisibility', 'off');
            end
            h(m) = plot(ax, x, P(q).val(:,m), mk{m}, 'Color', col, 'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', fc);
        end
        ylabel(ax, P(q).ylab);  ylim(ax, P(q).ylim);  xticks(ax, 100*noise_list);  xlim(ax, [-1 100*noise_list(end) + 1]);
        if q > 3, xlabel(ax, 'noise (% of SD)'); else, ax.XTickLabel = []; end
    end
    lg = legend(h, labels, 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off');  lg.Layout.Tile = 'south';
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
end
