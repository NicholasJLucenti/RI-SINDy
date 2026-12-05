function B = noise_init(nL, n_rep, n_m)
% NOISE_INIT  Empty results struct for noise_score (NaN = no fit at that slot,
% e.g. realizations 2..n_rep at 0% noise).
    z = nan(nL, n_rep, n_m);
    B = struct('ok', z, 'ex1', z, 'ex2', z, 'sust', z, 'amp1', z, 'amp2', z, 'rmse1', z, 'rmse2', z, 'rel', z);
    B.st = cell(nL, n_rep, n_m, 2);
end
