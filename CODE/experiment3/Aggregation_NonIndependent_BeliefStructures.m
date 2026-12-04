%% ================== Aggregation_NonIndependent_BeliefStructures ==================
function [best_fused_BPA, best_seq, best_metrics, all_results] = Aggregation_NonIndependent_BeliefStructures(BPA_matrix, lambda_matrix)
% AGGREGATION_NONINDEPENDENT_BELIEFSTRUCTURES
% Implementation of Yager's (2009) aggregation method for
% non-independent belief structures.
%
% The implementation incorporates exhaustive permutation search with
% O(M!) complexity and a heuristic sequence selection strategy for
% high-dimensional settings.
%
% Inputs:
%   BPA_matrix: M-by-nF matrix containing M evidence sources,
%               where each row represents a BPA.
%   lambda_matrix: M-by-M independence degree matrix,
%                  with all elements in the interval [0, 1].
%
% Outputs:
%   best_fused_BPA: Fused BPA corresponding to the selected sequence.
%   best_seq: Selected evidence aggregation sequence.
%   best_metrics: Structure containing the specificity, entropy,
%                 and certainty measures of the selected fused BPA.
%   all_results: Aggregation results and evaluation metrics for
%                all evaluated sequences.

    [M, nF] = size(BPA_matrix);
    K = round(log2(nF + 1)); 

    % ================== 1. Validation of Input Requirements ==================
    if size(lambda_matrix, 1) ~= M || size(lambda_matrix, 2) ~= M
        error('The independence degree matrix lambda_matrix must have dimensions M x M.');
    end

    if any(lambda_matrix(:) < 0) || any(lambda_matrix(:) > 1)
        error('All elements of the independence degree matrix must lie within [0, 1].');
    end

    % ================== 2. Aggregation Sequence Generation ==================
    if M <= 6
        % Perform exhaustive enumeration of all M! permutations
        % when the number of evidence sources is relatively small.
        all_seqs = perms(1:M); 
    else
        % For M > 6, employ a heuristic sequence selection strategy
        % motivated by Section 13 of Yager's paper.
        %
        % Calculate the information score (Sp + G) of each individual
        % feature-induced BPA and arrange the evidence sources in
        % descending order of their information scores.
        %
        % This strategy avoids the factorial computational cost
        % associated with exhaustive permutation enumeration.
        base_scores = zeros(1, M);

        for i = 1:M
            [Sp, ~, G] = Calculate_Metrics(BPA_matrix(i, :), K);
            base_scores(i) = Sp + G;
        end

        [~, heuristic_seq] = sort(base_scores, 'descend');

        % Retain only the heuristic aggregation sequence
        all_seqs = heuristic_seq;
    end

    num_seqs = size(all_seqs, 1);

    % Initialize the structure for storing all aggregation results
    all_results = struct('seq', cell(num_seqs, 1), ...
                         'fused_BPA', cell(num_seqs, 1), ...
                         'Sp', cell(num_seqs, 1), ...
                         'H', cell(num_seqs, 1), ...
                         'G', cell(num_seqs, 1), ...
                         'Score', cell(num_seqs, 1));

    % ================== 3. Sequential Aggregation and Metric Evaluation ==================
    for s = 1:num_seqs

        % Retrieve the current aggregation sequence
        current_seq = all_seqs(s, :);

        % 3.1 Iteratively calculate the discounting coefficients
        %     for the current aggregation sequence
        delta = zeros(1, M);

        % Assign full significance to the first evidence source
        delta(current_seq(1)) = 1; 

        for j = 2:M
            idx_j = current_seq(j);
            vals = zeros(1, j-1);

            for k = 1:j-1
                idx_k = current_seq(k);

                % Evaluate the significance of the current source
                % relative to each preceding evidence source
                vals(k) = max(1 - delta(idx_k), ...
                              lambda_matrix(idx_k, idx_j));
            end

            % Determine the discounting coefficient
            delta(idx_j) = min(vals);
        end

        % 3.2 Apply evidence discounting according to
        %     the significance weighting mechanism
        discounted_BPA = zeros(M, nF);

        for i = 1:M
            alpha = delta(i);
            m_original = BPA_matrix(i, :);

            % Discount the masses assigned to all proper subsets
            % of the frame of discernment
            discounted_BPA(i, 1:nF-1) = ...
                alpha .* m_original(1:nF-1);

            % Transfer the discounted mass to the full frame
            % of discernment
            discounted_BPA(i, nF) = ...
                1 - alpha + alpha * m_original(nF);
        end

        % 3.3 Sequentially combine the discounted BPAs
        %     using Dempster's combination rule
        m_fused = discounted_BPA(current_seq(1), :);

        for j = 2:M
            m_fused = DS_matrix_combination( ...
                K, m_fused, discounted_BPA(current_seq(j), :));
        end

        % 3.4 Calculate the evaluation metrics of the fused BPA
        [Sp, H, G] = Calculate_Metrics(m_fused, K);

        % Store the aggregation sequence and corresponding results
        all_results(s).seq = current_seq;
        all_results(s).fused_BPA = m_fused;
        all_results(s).Sp = Sp;
        all_results(s).H = H;
        all_results(s).G = G;

        % Calculate the overall information score
        all_results(s).Score = Sp + G; 
    end

    % ================== 4. Selection of the Best Evaluated Sequence ==================

    % Extract the information scores of all evaluated sequences
    scores = [all_results.Score];

    % Identify the sequence with the highest information score
    [~, best_idx] = max(scores);

    % Return the corresponding fused BPA and aggregation sequence
    best_fused_BPA = all_results(best_idx).fused_BPA;
    best_seq = all_results(best_idx).seq;

    % Return the evaluation metrics of the selected fused BPA
    best_metrics = struct('Sp', all_results(best_idx).Sp, ...
                          'H', all_results(best_idx).H, ...
                          'G', all_results(best_idx).G);
end


%% ================== Auxiliary Function: Uncertainty Metric Calculation ==================
function [Sp, H, G] = Calculate_Metrics(m, K)
% Calculate_Metrics - Calculate the specificity, entropy,
% and certainty measures of a basic probability assignment.
%
% Inputs:
%   m: Basic probability assignment vector.
%   K: Cardinality of the frame of discernment.
%
% Outputs:
%   Sp: Specificity measure.
%   H: Plausibility-based entropy measure.
%   G: Normalized certainty measure.

    nF = length(m);

    % Calculate the cardinality of each nonempty subset
    % using its binary representation
    cardinality = zeros(1, nF);

    for i = 1:nF
        cardinality(i) = sum(dec2bin(i) == '1'); 
    end

    % Calculate the specificity measure
    Sp = 1 - (1 / (K - 1)) * sum(m .* (cardinality - 1));

    % Initialize the plausibility vector
    Pl = zeros(1, nF);

    % Calculate the plausibility of each subset
    % with a positive assigned mass
    for j = 1:nF
        if m(j) > 0

            % Identify all subsets having a nonempty
            % intersection with the current subset
            intersect_mask = bitand(1:nF, j) > 0;

            % Sum the masses of the intersecting subsets
            Pl(j) = sum(m(intersect_mask));
        end
    end

    % Calculate the plausibility-based entropy measure
    H = 0;

    for j = 1:nF
        if m(j) > 0 && Pl(j) > 0
            H = H - m(j) * log(Pl(j));
        end
    end

    % Calculate the normalized certainty measure
    G = 1 - H / log(K);
end