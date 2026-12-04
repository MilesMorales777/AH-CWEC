function BPA = Gaussian_BPA(K, A)
% Gaussian_BPA - A generalized extension of Xu's Gaussian-based BPA
% generation method, applicable to any K >= 2.
%
% Inputs:
%   K: Number of classes.
%   A: 1-by-K vector of Gaussian responses or normalized probabilities.
%
% Output:
%   BPA: 1-by-(2^K-1) basic probability assignment vector.
%
% Focal element ordering:
%   Singleton sets {1}, {2}, ..., {K} are listed first,
%   followed by all two-element subsets in lexicographical order,
%   then all three-element subsets, and so on.
%   The full frame of discernment {1, 2, ..., K} is listed last.

    % Prevent negative values and handle all-zero inputs
    A = max(A, 0);
    sA = sum(A);
    if sA <= 0
        A = ones(1, K) / K;
    else
        A = A / sA;
    end

    NN = 2^K - 1;
    BPA = zeros(1, NN);

    % Sort responses in ascending order:
    % B(1) is the smallest and B(K) is the largest,
    % consistent with Xu's original implementation
    [B, index] = sort(A);     % B: 1-by-K, index: 1-by-K
    best_cls    = index(K);
    second_cls  = index(K-1);

    % Generalization of Xu's assignment strategy:
    %   - Assign the largest response to the corresponding singleton.
    %   - Assign the second-largest response to the two-element subset
    %     containing the two classes with the highest responses.
    %   - Assign the remaining responses to the full frame of discernment.
    mass_single = B(K);
    if K >= 2
        mass_pair = B(K-1);
    else
        mass_pair = 0;
    end

    if K > 2
        mass_frame = sum(B(1:K-2));
    else
        mass_frame = 0;
    end

    % Singleton focal elements are indexed from 1 to K
    BPA(best_cls) = BPA(best_cls) + mass_single;

    % Determine the index of the two-element subset {i,j},
    % preserving the lexicographical order:
    % {1,2}, {1,3}, ..., {K-1,K}
    i = min(best_cls, second_cls);
    j = max(best_cls, second_cls);

    if i ~= j
        pair_idx = pair_index(i, j, K);
        BPA(pair_idx) = BPA(pair_idx) + mass_pair;
    else
        % Defensive safeguard for a theoretically unexpected case
        mass_frame = mass_frame + mass_pair;
    end

    % The full frame of discernment {1,2,...,K}
    % always corresponds to the last index
    frame_idx = NN;
    BPA(frame_idx) = BPA(frame_idx) + mass_frame;

    % Perform final normalization to eliminate numerical errors
    sB = sum(BPA);
    if sB > 0
        BPA = BPA / sB;
    else
        BPA = ones(1, NN) / NN;
    end
end

% ========================================================================
% Auxiliary function: Index of a two-element subset {i,j}
% Compatible with the original implementation for K = 3
% ========================================================================
function idx = pair_index(i, j, K)
    % Assumption:
    %   1 <= i < j <= K
    %
    % Indexing convention:
    %   1,...,K: Singleton subsets.
    %   K+1,...,K+C(K,2): Two-element subsets in lexicographical order.
    %
    % Calculate the offset among all two-element subsets
    combos_before = 0;

    % Count all two-element subsets whose first element is smaller than i
    for a = 1:(i-1)
        combos_before = combos_before + (K - a);
    end

    % Count all two-element subsets whose first element is i
    % and whose second element is smaller than j
    combos_before = combos_before + (j - i - 1);

    % Return the corresponding focal element index
    idx = K + combos_before + 1;
end