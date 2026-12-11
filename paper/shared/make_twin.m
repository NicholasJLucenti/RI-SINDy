function [tg, X, dXdt, Xc] = make_twin(a, b, c, d, K0, n, tau, T, dt_sample, dt, noise)
    % synthetic Hes1 data: burn-in dropped, whole limit-cycle periods in T h, noise on the samples
    T_burn = 40;  h = 0.0025;  Tf = T_burn + T + 10;  N = round(Tf/h) + 1;  t = (0:N-1)'*h - T_burn;  L = round(tau/h);
    M = zeros(N,1);  P = zeros(N,1);  M(1) = 0.7;  P(1) = 1.0;
    for k = 2:N
        if k-1-L >= 1, Pd = P(k-1-L); else, Pd = P(1); end
        M(k) = M(k-1) + h*(-a*M(k-1) + b/(1 + (Pd/K0)^n));
        P(k) = P(k-1) + h*( c*M(k-1) - d*P(k-1));
    end
    w = t >= 0;  u = M(w) - mean(M(w));  tw = t(w);  up = tw(find(u(1:end-1) < 0 & u(2:end) >= 0));
    per = mean(diff(up));                                       % limit-cycle period
    T = round(floor(T/per)*per/dt)*dt;                          % whole periods, on the dt grid
    ts = linspace(0, T, round(T/dt_sample) + 1)';  tg = (0:dt:T)';
    Ms = interp1(t, M, ts);  Ps = interp1(t, P, ts);
    X  = [interp1(ts, Ms + noise*std(Ms)*randn(size(Ms)), tg, 'spline'), ...
          interp1(ts, Ps + noise*std(Ps)*randn(size(Ps)), tg, 'spline')];
    Xc = [interp1(t, M, tg), interp1(t, P, tg)];
    dXdt = [smooth_derivative(X(:,1), dt, 3, 11), smooth_derivative(X(:,2), dt, 3, 11)];
end
