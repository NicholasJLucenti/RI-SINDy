function Dc = nfkb_load(fn, dt, drop_spike, noise)
    % 5-min grid, first spike dropped, smoothed and min-max scaled with the clean series;
    % noise > 0 adds noise*SD before smoothing
    if nargin < 4, noise = 0; end
    T = readtable(fn, 'TextType', 'string');
    r = T(T.species == "p65_NT", :);  g = T(T.species == "IkBa_pct", :);
    tm = (0:5:795)';
    x = interp1(r.time_min, r.value, tm, 'linear', 'extrap');  y = interp1(g.time_min, g.value, tm, 'linear', 'extrap') / 100;
    if drop_spike
        [~, ip] = max(x(tm < 100));  [~, it] = min(x(ip:ip+30));  i0 = ip + it - 1;
        tm = tm(i0:end) - tm(i0);  x = x(i0:end);  y = y(i0:end);
    end
    xc = sgolayfilt(x, 3, 7);  yc = sgolayfilt(y, 3, 7);
    if noise > 0
        x = sgolayfilt(x + noise*std(x)*randn(size(x)), 3, 7);  y = sgolayfilt(y + noise*std(y)*randn(size(y)), 3, 7);
    else
        x = xc;  y = yc;
    end
    x = (x - min(xc)) / (max(xc) - min(xc));  y = (y - min(yc)) / (max(yc) - min(yc));
    th = tm / 60;  t = (0:dt:th(end))';
    Dc.t = t;  Dc.X = max([interp1(th, x, t, 'spline'), interp1(th, y, t, 'spline')], 0);
    Dc.dX = [smooth_derivative(Dc.X(:,1), dt, 3, 11), smooth_derivative(Dc.X(:,2), dt, 3, 11)];
end
