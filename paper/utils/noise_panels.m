function P = noise_panels(B, struct_lab, sp, amp_lim, rmse_lim)
% NOISE_PANELS  The six panels of plot_noise_metrics from a noise_score struct:
% regulated-eq and other-eq structure (% of all fits), sustained oscillation
% (% of all fits), amplitude ratio of species 1 and RMSE of both species
% (mean and SD over converged fits). If B has a leading cell dimension
% (several cells), fits of all cells are pooled.
    nfit = sum(~isnan(B.ok), 2);
    rate = @(F) 100 * squeeze(sum(F, 2, 'omitnan') ./ nfit);
    mn = @(F) squeeze(mean(F, 2, 'omitnan'));  sd = @(F) squeeze(std(F, 0, 2, 'omitnan'));
    P = struct('val', {rate(B.ex1), rate(B.ex2), rate(B.sust), mn(B.amp1), mn(B.rmse1), mn(B.rmse2)}, ...
               'sd',  {[], [], [], sd(B.amp1), sd(B.rmse1), sd(B.rmse2)}, ...
               'ylab', {struct_lab{1}, struct_lab{2}, 'sustained oscillation (%)', [sp{1} ' amplitude ratio'], ...
                        ['RMSE ' sp{1}], ['RMSE ' sp{2}]}, ...
               'ylim', {[-3 103], [-3 103], [-3 103], amp_lim, rmse_lim, rmse_lim});
end
