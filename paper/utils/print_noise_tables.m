function print_noise_tables(B, labels, noise_list, eq_lab, sp, col_names)
% PRINT_NOISE_TABLES  Console tables for the noise-realization results:
% rates over all fits / over converged fits, and mean +/- SD of the
% continuous metrics over converged fits; most frequent structures.
    n_m = numel(labels);  nL = numel(noise_list);
    ms = @(v) sprintf('%.2f+/-%.2f', mean(v, 'omitnan'), std(v, 'omitnan'));
    fprintf('\nRates: %% of all fits (non-converged count as failures) / %% of converged fits\n');
    fprintf('%-18s %6s %5s %6s %18s %18s %16s\n', 'method', 'noise', 'fits', 'conv', eq_lab{1}, eq_lab{2}, 'sustained');
    for m = 1:n_m
        for l = 1:nL
            ok = B.ok(l,:,m);  nf = sum(~isnan(ok));  nc = sum(ok == 1);
            r = @(F) [100*sum(F(l,:,m), 'omitnan')/nf, 100*sum(F(l,:,m), 'omitnan')/max(nc, 1)];
            a = r(B.ex1);  b = r(B.ex2);  c = r(B.sust);
            fprintf('%-18s %5.0f%% %5d %5.0f%% %8.0f%% / %5.1f%% %8.0f%% / %5.1f%% %6.0f%% / %5.1f%%\n', labels{m}, ...
                    100*noise_list(l), nf, 100*nc/nf, a, b, c);
        end
    end
    fprintf('\nMean +/- SD over converged fits\n');
    fprintf('%-18s %6s %13s %13s %13s %13s %13s\n', 'method', 'noise', ['amp ' sp{1}], ['amp ' sp{2}], ...
            ['RMSE ' sp{1}], ['RMSE ' sp{2}], 'rel L2 (sys)');
    for m = 1:n_m
        for l = 1:nL
            g = @(F) F(l,:,m);
            fprintf('%-18s %5.0f%% %13s %13s %13s %13s %13s\n', labels{m}, 100*noise_list(l), ms(g(B.amp1)), ...
                    ms(g(B.amp2)), ms(g(B.rmse1)), ms(g(B.rmse2)), ms(g(B.rel)));
        end
    end
    fprintf('(rel L2 is system-wide: both variables stacked)\n');
    fprintf('\nMost frequent structures per method (converged fits, all noise levels pooled)\n');
    nm_of = @(p) strjoin(col_names(p == '1'), ',');  eqn = {'regulated', 'other'};
    for m = 1:n_m
        for e = 1:2
            S = B.st(:,:,m,e);  S = S(~cellfun(@isempty, S));
            if isempty(S), continue; end
            [u, ~, k] = unique(S);  cnt = accumarray(k(:), 1);  [cnt, o] = sort(cnt, 'descend');  u = u(o);
            txt = arrayfun(@(i) sprintf('{%s} %.0f%%', nm_of(u{i}), 100*cnt(i)/sum(cnt)), 1:min(3, numel(u)), 'UniformOutput', false);
            fprintf('%-18s %-9s %s\n', labels{m}, eqn{e}, strjoin(txt, ';  '));
        end
    end
end
