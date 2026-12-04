%% ================== GlobalDiscount_PearsonAndSpearman ==================
function [fused_BPA, alpha_S, discounted_BPA] = GlobalDiscount_PearsonAndSpearman(data, BPA_matrix)
% GLOBALDISCOUNT_PEARSONANDSPEARMAN
% MATLAB implementation of a global evidence discounting method
% based on Pearson and Spearman correlation coefficients for
% dependent evidence fusion.
%
% This function supports two input modes to improve computational
% efficiency during repeated evidence fusion:
%   1. Raw feature data for estimating Pearson and Spearman
%      correlation coefficients.
%   2. A precomputed discounting coefficient vector of size 1-by-M.
%
% Inputs:
%   data: Training feature matrix or a precomputed row vector
%         of discounting coefficients.
%
%   BPA_matrix: M-by-nF matrix containing M evidence sources,
%               where each row represents an individual BPA.
%
% Outputs:
%   fused_BPA: Final fused basic probability assignment.
%   alpha_S: Combined discounting coefficients of the evidence sources.
%   discounted_BPA: Matrix containing the discounted BPAs.

    [M, nF] = size(BPA_matrix);

    % ================== 1. Calculate Discounting Coefficients ==================

    % Determine whether the input contains raw feature data
    % or precomputed discounting coefficients
    if size(data, 1) == 1 && size(data, 2) == M

        % Directly reuse the precomputed discounting coefficients
        % to avoid repeated correlation estimation
        alpha_S = data; 

    else

        % Calculate the Pearson and Spearman correlation matrices
        % using MATLAB's built-in correlation function
        R_pearson = corr(data, 'type', 'Pearson');
        R_spearman = corr(data, 'type', 'Spearman');

        % Construct nonnegative dependence matrices using
        % the absolute values of the correlation coefficients.
        %
        % Pearson correlation characterizes linear associations,
        % whereas Spearman correlation characterizes monotonic
        % associations between features.
        D_P = abs(R_pearson);
        D_S = abs(R_spearman);

        % Calculate the total Pearson-based and Spearman-based
        % dependence scores of each evidence source according to
        % Eqs. (9) and (10) of the reference paper
        W_P = sum(D_P, 1);
        W_S = sum(D_S, 1);

        % Calculate the corresponding discounting coefficients
        % according to Eqs. (11) and (12) of the reference paper:
        %
        %   pi_i  = 1 / W_P(i)
        %   phi_i = 1 / W_S(i)
        pi_i = 1 ./ W_P;
        phi_i = 1 ./ W_S;

        % Calculate the combined discounting coefficients
        % according to Eq. (13) of the reference paper:
        %
        %   varpi_i = pi_i * phi_i
        alpha_S = pi_i .* phi_i;
    end

    % ================== 2. Global Evidence Discounting ==================

    % Apply the evidence discounting mechanism according to Eq. (4)
    % of the reference paper
    discounted_BPA = zeros(M, nF);

    for i = 1:M

        % Retrieve the combined discounting coefficient
        % of the current evidence source
        alpha = alpha_S(i);

        % Retrieve the original BPA of the current evidence source
        m_original = BPA_matrix(i, :);

        % Discount the masses assigned to all nonempty proper subsets
        % of the frame of discernment:
        %
        %   m_discounted(A) = alpha * m_original(A)
        discounted_BPA(i, 1:nF-1) = alpha .* m_original(1:nF-1);

        % Transfer the discounted belief mass to the full frame
        % of discernment, which corresponds to the last column:
        %
        %   m_discounted(Theta) = 1 - alpha + alpha * m_original(Theta)
        discounted_BPA(i, nF) = 1 - alpha + alpha * m_original(nF);
    end

    % ================== 3. Sequential Evidence Combination ==================

    % Determine the cardinality of the frame of discernment (FOD)
    % from the number of nonempty subsets.
    %
    % Since nF = 2^K - 1, the frame cardinality is calculated as:
    %
    %   K = log2(nF + 1)
    FOD = round(log2(nF + 1)); 

    % Initialize the fused BPA using the first discounted evidence source
    fused_BPA = discounted_BPA(1, :);

    % Sequentially combine all remaining discounted evidence sources
    % using Dempster's combination rule
    for i = 2:M

        % Call the external matrix-based Dempster combination function
        fused_BPA = DS_matrix_combination( ...
            FOD, fused_BPA, discounted_BPA(i, :));
    end
end