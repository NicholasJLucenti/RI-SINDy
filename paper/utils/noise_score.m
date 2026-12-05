function B = noise_score(B, l, r, R, ireg, target, libfun_kn, t, Xn, Xref, dvar, tau, dt, T_sim, osc_frac, sim_fn, score_fn)
% NOISE_SCORE  Score one fit of every method for the noise-realization figures.
%
% B         results struct (noise_score with B = [] creates it; see below)
% l, r      noise level and realization index
% R         output of fit_all_methods
% ireg      index of the regulated equation (column of Xi with the Hill term)
% target    {regulated-eq support, other-eq support}, logical rows
% Xn, Xref  data the methods were fitted to, and the noise-free reference
% sim_fn, score_fn  handles to the script's simulate and score_model
%
% Fields [nL x n_rep x n_m]: ok, ex1 (regulated eq = target{1}), ex2 (other
% eq = target{2}), sust, amp1, amp2, rmse1, rmse2, rel (system-wide);
% st{l,r,m,e}: support pattern of equation e (1 regulated, 2 other).
% A fit that does not converge counts as a failure in ex1, ex2, sust and is
% NaN in the continuous metrics (left out of means).
    n_m = numel(R.Xi);  io = 3 - ireg;
    for m = 1:n_m
        B.ok(l,r,m) = R.ok(m);
        if ~R.ok(m), B.ex1(l,r,m) = 0;  B.ex2(l,r,m) = 0;  B.sust(l,r,m) = 0;  continue; end
        Xi = R.Xi{m};
        B.ex1(l,r,m) = isequal(Xi(:,ireg)' ~= 0, target{1});
        B.ex2(l,r,m) = isequal(Xi(:,io)' ~= 0, target{2});
        B.st{l,r,m,1} = char('0' + (Xi(:,ireg)' ~= 0));  B.st{l,r,m,2} = char('0' + (Xi(:,io)' ~= 0));
        lib = @(a, b, d) libfun_kn(a, b, d, R.k0(m), R.n(m));
        s = score_fn(sim_fn(Xi, lib, t, Xn, dvar, tau, dt, T_sim, R.off(m,:)), Xref, dt, osc_frac);
        B.sust(l,r,m) = s.sustained;  B.amp1(l,r,m) = s.amp(1);  B.amp2(l,r,m) = s.amp(2);
        B.rmse1(l,r,m) = s.rmse(1);  B.rmse2(l,r,m) = s.rmse(2);  B.rel(l,r,m) = s.rel_sys;
    end
end
