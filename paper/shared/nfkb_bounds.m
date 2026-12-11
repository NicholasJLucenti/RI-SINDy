function [lb, ub] = nfkb_bounds(y, t_half_x, t_half_y)
    % sign bounds as for p53; decay bounds from the p65 export and IkBa half-lives
    lb = {[0, -inf, -inf, -inf, -inf, -inf], [0, 0, 0, -inf, -inf, -inf]};
    ub = {[inf, 0, 0, 0, 0, -log(2)/(t_half_x*mean(y))], [0, inf, inf, -log(2)/t_half_y, 0, 0]};
end
