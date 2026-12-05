function fig = plot_method_grid(t, X, sims, ok, labels, opt)
% PLOT_METHOD_GRID  Data and the free-running model of every method, one
% panel per method (3 x 3 for nine methods), in the same style for every
% system in the paper.
%
%   fig = PLOT_METHOD_GRID(t, X, sims, ok, labels, opt)
%
% t, X      data time [N x 1] and states [N x 2]
% sims      1 x n_m cell, sims{m} = model run on its own from the first data
%           point, [nS x 2] on the grid (0:nS-1)*opt.dt
% ok        1 x n_m logical, false = did not converge (panel says so)
% labels    1 x n_m method names
% opt       struct:
%   dt, T_show   simulation step and x-axis limit (h)
%   species      {'name 1', 'name 2'}
%   ylim         [lo hi]
%   t_fit        end of the fitted window (dotted line), [] for none
%   obs          {t1, y1; t2, y2} measured points (markers), [] for none
%   band         struct('lo', [nB x 2], 'hi', [nB x 2]) for method 1, [] for none
%   ylab         y-axis label
%
% Species 1 green, species 2 magenta; data solid, model dashed; the 90%
% band of method 1 (RI-SINDy) shaded in its own panel.

    col = {[0.10 0.60 0.20], [0.80 0.20 0.60]};  mk = {'o', 'x'};
    n_m = numel(labels);  nr = ceil(n_m/3);
    fig = figure('Color', 'w', 'Position', [40 40 1200 330*nr + 120]);
    tl = tiledlayout(fig, nr, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    hl = gobjects(0);  nl = {};
    for m = 1:n_m
        ax = nexttile(tl);  hold(ax, 'on');  box(ax, 'on');
        if m == 1 && ~isempty(opt.band) && ok(1)
            tb = (0:size(opt.band.lo, 1)-1)'*opt.dt;
            for d = 1:2
                hb(d) = fill(ax, [tb; flipud(tb)], [opt.band.hi(:,d); flipud(opt.band.lo(:,d))], col{d}, ...
                             'FaceAlpha', 0.18, 'EdgeColor', 'none'); %#ok<AGROW>
            end
        end
        for d = 1:2
            hd(d) = plot(ax, t, X(:,d), '-', 'Color', col{d}, 'LineWidth', 1.6); %#ok<AGROW>
            if ~isempty(opt.obs)
                ho(d) = plot(ax, opt.obs{d,1}, opt.obs{d,2}, mk{d}, 'Color', 0.7*col{d}, 'MarkerSize', 5, 'LineWidth', 1); %#ok<AGROW>
            end
        end
        if ok(m)
            S = sims{m};  ts = (0:size(S,1)-1)'*opt.dt;  keep = ts <= opt.T_show;
            if all(isfinite(S(keep,:)), 'all')
                for d = 1:2, hm(d) = plot(ax, ts(keep), S(keep,d), '--', 'Color', col{d}, 'LineWidth', 2); end %#ok<AGROW>
            else
                text(ax, opt.T_show/2, mean(opt.ylim), 'model diverged', 'HorizontalAlignment', 'center', 'FontAngle', 'italic');
            end
        else
            text(ax, opt.T_show/2, mean(opt.ylim), 'did not converge', 'HorizontalAlignment', 'center', 'FontAngle', 'italic');
        end
        if ~isempty(opt.t_fit), xline(ax, opt.t_fit, 'k:', 'LineWidth', 1.2); end
        xlim(ax, [0 opt.T_show]);  ylim(ax, opt.ylim);
        title(ax, labels{m}, 'FontWeight', 'normal');
        if mod(m, 3) ~= 1, ax.YTickLabel = []; else, ylabel(ax, opt.ylab); end
        if m <= n_m - 3, ax.XTickLabel = []; else, xlabel(ax, 'time (h)'); end
        if m == 1                                       % legend handles from the first panel
            hl = hd;  nl = strcat(opt.species, ' data');
            if ~isempty(opt.obs), hl = [hl, ho]; nl = [nl, strcat(opt.species, ' measured')]; end %#ok<AGROW>
            if exist('hm', 'var'), hl = [hl, hm]; nl = [nl, strcat(opt.species, ' model')]; end %#ok<AGROW>
            if exist('hb', 'var'), hl = [hl, hb]; nl = [nl, strcat(opt.species, ' 90% band')]; end %#ok<AGROW>
        end
    end
    lg = legend(hl, nl, 'Orientation', 'horizontal', 'NumColumns', min(4, numel(hl)), 'Box', 'off');
    lg.Layout.Tile = 'south';
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 18);
end
