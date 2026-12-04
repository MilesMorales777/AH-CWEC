%% ================== GlobalDiscount_MI ==================
function [fused_BPA, alpha_S, discounted_BPA] = GlobalDiscount_MI(data, BPA_matrix)
% GLOBALDISCOUNT_MI
% MATLAB implementation of a global evidence discounting method
% based on mutual information for dependent evidence fusion.
%
% This function supports two input modes to improve computational
% efficiency during repeated evidence fusion:
%   1. Raw feature data for estimating normalized mutual information.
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
%   alpha_S: Discounting coefficients of the evidence sources.
%   discounted_BPA: Matrix containing the discounted BPAs.

    [M, nF] = size(BPA_matrix);

    % ================== 1. Calculate Discounting Coefficients ==================

    % Determine whether the input contains raw feature data
    % or precomputed discounting coefficients
    if size(data, 1) == 1 && size(data, 2) == M

        % Directly reuse the precomputed discounting coefficients
        % to avoid repeated mutual information estimation
        alpha_S = data; 

    else

        % Calculate mutual information and discounting coefficients
        % according to Section III-B of the reference paper
        N = size(data, 1);

        % Initialize the normalized mutual information matrix
        Rg = zeros(M, M);

        % Specify the number of histogram bins for each feature
        bins = 10;        

        for i = 1:M
            for j = 1:M

                if i == j

                    % Set the self-association coefficient to one
                    Rg(i, j) = 1.0; 

                else

                    % Extract the two feature vectors
                    X = data(:, i);
                    Y = data(:, j);

                    % Construct a two-dimensional histogram to estimate
                    % the joint distribution of the two features
                    [count, ~, ~] = histcounts2(X, Y, [bins, bins]);

                    % Estimate the joint probability distribution
                    Pxy = count / N; 

                    % Obtain the marginal probability distributions
                    Px = sum(Pxy, 2);
                    Py = sum(Pxy, 1);

                    % Retain positive probability values to avoid
                    % evaluating logarithms of zero
                    px_nz = Px(Px > 0);
                    py_nz = Py(Py > 0);
                    pxy_nz = Pxy(Pxy > 0);

                    % Calculate the marginal Shannon entropies
                    Hx = -sum(px_nz .* log(px_nz));
                    Hy = -sum(py_nz .* log(py_nz));

                    % Calculate the joint Shannon entropy
                    Hxy = -sum(pxy_nz .* log(pxy_nz));

                    % Calculate mutual information between X and Y:
                    %
                    %   I(X;Y) = H(X) + H(Y) - H(X,Y)
                    I_XY = Hx + Hy - Hxy;

                    % Suppress negligible mutual information values
                    % caused by numerical precision errors
                    if I_XY < 1e-12
                        I_XY = 0;
                    end

                    % Calculate normalized mutual information:
                    %
                    %   Rg(i,j) = I(X;Y) / sqrt(H(X) * H(Y))
                    Rg(i, j) = I_XY / sqrt(Hx * Hy);
                end
            end
        end

        % Calculate the total association score of each evidence source
        T_S = sum(Rg, 1);

        % Calculate the corresponding discounting coefficients
        alpha_S = 1 ./ T_S; 
    end

    % ================== 2. Global Evidence Discounting ==================

    % Apply the evidence discounting mechanism according to Eq. (4)
    % of the reference paper
    discounted_BPA = zeros(M, nF);

    for i = 1:M

        % Retrieve the discounting coefficient of the current source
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