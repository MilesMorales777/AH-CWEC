%% ================== CDRC (Cautious Dempster Combination Rule) ==================
function [m_cautious_norm, m_cautious_unnorm, w_cautious] = CDRC(BPA_matrix)
% CDRC - MATLAB implementation of the cautious conjunctive rule
% proposed by Thierry Denoeux (2008) and its normalized variant.
%
% This implementation employs canonical conjunctive decomposition
% and fast Mobius transforms for evidence combination.
%
% Input:
%   BPA_matrix: M-by-nF matrix containing M basic probability
%               assignments (BPAs).
%               Each row represents an individual evidence source.
%               Both complete and reduced power-set representations
%               are supported.
%
% Outputs:
%   m_cautious_norm: Normalized cautiously combined BPA.
%   m_cautious_unnorm: Unnormalized cautiously combined BPA.
%   w_cautious: Canonical weights obtained through cautious combination.

    [M, nF] = size(BPA_matrix);
    is_reduced = false;

    % ================== 1. Determine the Frame Cardinality ==================

    % Automatically determine the cardinality K of the frame of
    % discernment and include the empty set when necessary
    K_test = log2(nF);

    if mod(K_test, 1) ~= 0
        if mod(log2(nF + 1), 1) == 0
            is_reduced = true;
            K = log2(nF + 1);

            % Insert the empty set at the first position
            BPA_matrix = [zeros(M, 1), BPA_matrix];
        else
            error('The number of columns in BPA_matrix must be either 2^K or 2^K-1.');
        end
    else
        K = K_test;
    end

    % Number of subsets in the complete power set, including the empty set
    nF_full = 2^K;

    % ================== 2. Ensure Nondogmatic Belief Structures ==================

    % Introduce a small positive mass on the full frame of discernment
    % when necessary to ensure nondogmatic belief structures
    epsilon = 1e-12;

    for i = 1:M
        if BPA_matrix(i, end) < epsilon

            % Apply a small discount to the original BPA
            BPA_matrix(i, :) = BPA_matrix(i, :) * (1 - epsilon);

            % Transfer the discounted mass to the full frame
            % of discernment
            BPA_matrix(i, end) = BPA_matrix(i, end) + epsilon;
        end
    end

    % ================== 3. Canonical Conjunctive Decomposition ==================

    % Initialize the matrix of logarithmic canonical weights
    ln_w_matrix = zeros(M, nF_full);

    for i = 1:M

        % Retrieve the BPA of the current evidence source
        m = BPA_matrix(i, :);

        % Transform the mass function into its commonality function
        q = FMT_superset_sum(m, K);

        % Prevent numerical instability caused by logarithms of zero
        q(q < 1e-15) = 1e-15;

        % Calculate logarithmic canonical conjunctive weights
        % using the inverse Mobius transform
        ln_w = FMT_superset_inv(-log(q), K);

        % Store the logarithmic canonical weights
        ln_w_matrix(i, :) = ln_w;
    end

    % ================== 4. Cautious Conjunctive Combination ==================

    % Apply the cautious rule by selecting the minimum logarithmic
    % canonical weight across all evidence sources
    ln_w_cautious = min(ln_w_matrix, [], 1);

    % Determine the logarithmic weight associated with the full frame
    % of discernment to maintain the decomposition constraint
    ln_w_cautious(end) = -sum(ln_w_cautious(1:end-1));

    % ================== 5. Reconstruct the Combined BPA ==================

    % Apply the superset summation transform to the combined
    % logarithmic canonical weights
    y_cautious = FMT_superset_sum(ln_w_cautious, K);

    % Reconstruct the combined commonality function
    q_cautious = exp(-y_cautious);

    % Recover the unnormalized combined mass function
    % using the inverse Mobius transform
    m_cautious_unnorm = FMT_superset_inv(q_cautious, K);

    % Remove negligible and negative mass values
    m_cautious_unnorm(m_cautious_unnorm < 1e-14) = 0;

    % Recover the canonical weights from their logarithmic representation,
    % excluding the weight associated with the full frame
    w_cautious = exp(ln_w_cautious(1:end-1));

    % ================== 6. Normalized Cautious Combination ==================

    % Initialize the normalized combined BPA
    m_cautious_norm = m_cautious_unnorm;

    % Retrieve the conflict mass assigned to the empty set
    conflict_mass = m_cautious_norm(1);

    % Introduce a numerical tolerance to avoid unstable normalization
    % under near-total conflict
    if conflict_mass < 1 - 1e-7

        % Calculate the normalization factor
        k_norm = 1 / (1 - conflict_mass);

        % Normalize the combined mass function
        m_cautious_norm = m_cautious_norm * k_norm;

        % Set the mass assigned to the empty set to zero
        m_cautious_norm(1) = 0;

    else

        % Numerical safeguard for total or near-total conflict:
        % return a vacuous belief assignment instead of performing
        % unstable normalization.
        %
        % Assign the entire belief mass to the full frame of discernment
        % without issuing a warning
        m_cautious_norm = zeros(1, nF_full);
        m_cautious_norm(end) = 1;
    end

    % ================== 7. Restore the Original Output Representation ==================

    % Remove the empty-set component if the original input
    % uses the reduced power-set representation
    if is_reduced
        m_cautious_norm = m_cautious_norm(2:end);
        m_cautious_unnorm = m_cautious_unnorm(2:end);
    end
end


%% ================== Helper: Fast Superset Summation Transform ==================
function y = FMT_superset_sum(x, K)
% FMT_superset_sum - Compute the fast superset summation transform.
%
% The transform calculates the sum of the input values associated
% with all supersets of each subset in the power set.
%
% Inputs:
%   x: Input vector defined over the complete power set.
%   K: Cardinality of the frame of discernment.
%
% Output:
%   y: Superset-transformed vector.

    % Initialize the transformed vector
    y = x;

    % Perform the fast superset summation transform
    % along each binary dimension
    for i = 1:K

        % Determine the step size for the current binary dimension
        step = 2^(i-1);

        % Traverse the corresponding blocks of the power-set vector
        for j = 0:(2^i):(2^K - 1)

            % Accumulate contributions from the corresponding supersets
            for k = 1:step
                y(j + k) = y(j + k) + y(j + k + step);
            end
        end
    end
end


%% ================== Helper: Fast Inverse Superset Mobius Transform ==================
function x = FMT_superset_inv(y, K)
% FMT_superset_inv - Compute the fast inverse superset Mobius transform.
%
% This function reconstructs the original vector from its
% superset summation representation.
%
% Inputs:
%   y: Superset-transformed vector.
%   K: Cardinality of the frame of discernment.
%
% Output:
%   x: Reconstructed vector defined over the complete power set.

    % Initialize the reconstructed vector
    x = y;

    % Perform the inverse transform along each binary dimension
    for i = 1:K

        % Determine the step size for the current binary dimension
        step = 2^(i-1);

        % Traverse the corresponding blocks of the power-set vector
        for j = 0:(2^i):(2^K - 1)

            % Remove contributions from the corresponding supersets
            for k = 1:step
                x(j + k) = x(j + k) - x(j + k + step);
            end
        end
    end
end