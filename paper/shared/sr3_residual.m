function res = sr3_residual(q, X, d, dXdt, Xi, libfun_kn)
    % the last entry keeps the Hill column from vanishing
    Th  = libfun_kn(X(:,1), X(:,2), d, q(1), q(2));
    res = [reshape(Th*Xi - dXdt, [], 1); 5/max(norm(Th(:,end)), 1e-6)];
end
