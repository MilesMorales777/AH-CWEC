function varargout = LBBFSA(action, varargin)
% LBBFSA - Local Belief-Based Feature Selection Algorithm.
%
% Implementation details:
%   - The default search grid for lambda is [0, 1] with a step size of 0.1.
%   - The neighborhood relation is constructed according to Definition 4.1:
%     the element-wise absolute differences must not exceed lambda
%     across all selected features.
%   - Forward greedy search and minimal reduct pruning are employed
%     to identify a reduced feature subset.
%   - Gaussian-based BPA generation is additionally supported.
%
% Supported actions:
%   'train': Train the feature selection model.
%   'select': Select feature-induced BPAs using the trained model.
%   'generate_bpa': Generate a BPA from Gaussian response values.
%
% Usage:
%   model = LBBFSA('train', X_train, y_train);
%   model = LBBFSA('train', X_train, y_train, lambda_grid);
%   Selected_CBPA = LBBFSA('select', CBPA, model);
%   BPA = LBBFSA('generate_bpa', K, A);

    switch lower(action)
        case 'train'
            model = train_lbbfsa(varargin{:});
            varargout{1} = model;

        case 'select'
            Selected_CBPA = apply_lbbfsa(varargin{:});
            varargout{1} = Selected_CBPA;

        case 'generate_bpa'

            % Provide an interface to the Gaussian-based BPA
            % generation function
            BPA = Gaussian_BPA(varargin{:});
            varargout{1} = BPA;

        otherwise
            error('Unknown action. Use ''train'', ''select'', or ''generate_bpa''.');
    end
end


%% ========================= 1. Model Training =========================
function model = train_lbbfsa(X_train, y_train, lambda_grid)
% TRAIN_LBBFSA
% Train the LBBFSA feature selection model by evaluating candidate
% neighborhood thresholds.
%
% Inputs:
%   X_train: Training feature matrix.
%   y_train: Training class labels.
%   lambda_grid: Candidate neighborhood thresholds.
%                The default grid is 0:0.1:1.
%
% Output:
%   model: Structure containing the selected feature indices,
%          optimal evaluated neighborhood threshold, belief values,
%          and candidate search results.

    X_train = double(X_train);
    y_train = y_train(:);

    % Set the default neighborhood threshold grid if necessary
    if nargin < 3 || isempty(lambda_grid)
        lambda_grid = 0:0.1:1;
    end

    % Remove duplicate candidate thresholds
    lambda_grid = unique(lambda_grid(:)');

    % Determine the number of input features
    [~, m] = size(X_train);

    % Initialize the structure for storing candidate evaluation results
    all_results = struct( ...
        'lambda', cell(numel(lambda_grid),1), ...
        'selected_idx', cell(numel(lambda_grid),1), ...
        'num_selected', cell(numel(lambda_grid),1), ...
        'bel_full', cell(numel(lambda_grid),1), ...
        'bel_selected', cell(numel(lambda_grid),1));

    % Candidate selection criteria:
    %   1. Maximize the belief value of the selected feature subset.
    %   2. In the case of a tie, prefer the subset with fewer features.
    %   3. If a tie remains, prefer the smaller lambda value.
    best_score = -inf;
    best_num_selected = inf;
    best_lambda = inf;
    best_result = [];

    % Evaluate each candidate neighborhood threshold
    for i = 1:numel(lambda_grid)

        % Retrieve the current candidate threshold
        lambda = lambda_grid(i);

        % Perform feature selection for the current threshold
        result_i = run_single_lambda(X_train, y_train, lambda);

        % Store the candidate evaluation results
        all_results(i).lambda = lambda;
        all_results(i).selected_idx = result_i.selected_idx;
        all_results(i).num_selected = result_i.num_selected;
        all_results(i).bel_full = result_i.bel_full;
        all_results(i).bel_selected = result_i.bel_selected;

        % Retrieve the evaluation score and subset cardinality
        score = result_i.bel_selected;
        num_selected = result_i.num_selected;

        % Determine whether the current candidate improves
        % upon the best previously evaluated configuration
        is_better = false;

        if score > best_score + 1e-12
            is_better = true;

        elseif abs(score - best_score) <= 1e-12

            % Prefer a smaller feature subset when belief values are tied
            if num_selected < best_num_selected
                is_better = true;

            % Prefer a smaller threshold when subset sizes are also tied
            elseif num_selected == best_num_selected && lambda < best_lambda
                is_better = true;
            end
        end

        % Update the best evaluated configuration
        if is_better
            best_score = score;
            best_num_selected = num_selected;
            best_lambda = lambda;
            best_result = result_i;
        end
    end

    % Package the selected model and candidate search results
    model = best_result;
    model.lambda_grid = lambda_grid;
    model.search_results = all_results;
end


%% ========================= Helper: Feature Selection for a Fixed Threshold =========================
function result = run_single_lambda(X_train, y_train, lambda)
% RUN_SINGLE_LAMBDA
% Perform forward greedy feature selection and reduct pruning
% for a fixed neighborhood threshold.
%
% Inputs:
%   X_train: Training feature matrix.
%   y_train: Training class labels.
%   lambda: Neighborhood threshold.
%
% Output:
%   result: Feature selection results for the specified threshold.

    [~, m] = size(X_train);

    % Specify the numerical tolerance for belief comparisons
    tol = 1e-12;

    % Define the complete feature set
    A = 1:m;

    % Calculate the belief value of the complete feature set
    bel_full = class_belief_lambda(X_train, y_train, A, lambda);

    % Initialize the selected and remaining feature sets
    B = [];
    remaining = A;

    % Calculate the initial belief value of the empty feature set
    bel_current = class_belief_lambda(X_train, y_train, B, lambda);

    % -------------------- Forward Greedy Search --------------------

    % Continue adding features until the target belief value
    % is reached or no candidate features remain
    while ~isempty(remaining) && (bel_current < bel_full - tol)

        % Initialize the belief scores of candidate feature subsets
        cand_bel = -inf(1, numel(remaining));

        % Evaluate the contribution of each remaining feature
        for t = 1:numel(remaining)
            a = remaining(t);

            cand_bel(t) = class_belief_lambda( ...
                X_train, y_train, [B, a], lambda);
        end

        % Give priority to a feature that directly enables the
        % selected subset to reach the full-set belief value
        hit = find(abs(cand_bel - bel_full) <= tol, 1, 'first');

        if ~isempty(hit)
            B = [B, remaining(hit)];
            bel_current = cand_bel(hit);
            break;
        end

        % Identify the candidate yielding the highest belief value
        [bel_best, best_pos] = max(cand_bel);

        % Terminate the search if no valid candidate is available
        if isempty(best_pos) || ~isfinite(bel_best)
            break;
        end

        % Add the selected feature to the current subset
        B = [B, remaining(best_pos)];

        % Remove the selected feature from the remaining candidates
        remaining(best_pos) = [];

        % Update the belief value of the selected feature subset
        bel_current = bel_best;
    end

    % -------------------- Minimal Reduct Pruning --------------------

    % Iteratively remove unnecessary features while preserving
    % the belief value of the complete feature set
    changed = true;

    while changed && numel(B) > 1
        changed = false;

        for k = 1:numel(B)

            % Construct a trial subset by removing one feature
            trial = B;
            trial(k) = [];

            % Retain the reduced subset if its belief value
            % remains equal to that of the complete feature set
            if abs(class_belief_lambda( ...
                    X_train, y_train, trial, lambda) ...
                    - bel_full) <= tol

                B = trial;
                changed = true;
                break;
            end
        end
    end

    % Package the feature selection results
    result = struct();

    % Store the selected feature indices in ascending order
    result.selected_idx = sort(B);

    % Store the neighborhood threshold and belief values
    result.lambda = lambda;
    result.bel_full = bel_full;
    result.bel_selected = class_belief_lambda( ...
        X_train, y_train, B, lambda);

    % Store the number of selected features
    result.num_selected = numel(B);
end


%% ========================= 2. Feature Selection =========================
function Selected_CBPA = apply_lbbfsa(CBPA, model)
% APPLY_LBBFSA
% Select feature-induced BPAs according to the trained LBBFSA model.
%
% Inputs:
%   CBPA: Matrix containing the original feature-induced BPAs.
%   model: Trained LBBFSA feature selection model.
%
% Output:
%   Selected_CBPA: BPA matrix corresponding to the selected features.

    % Retrieve the selected feature indices
    selected_idx = model.selected_idx;

    % Extract the BPAs associated with the selected features
    Selected_CBPA = CBPA(selected_idx, :);
end


%% ========================= 3. Class Belief Calculation =========================
function bel_d = class_belief_lambda(X, y, feat_idx, lambda)
% CLASS_BELIEF_LAMBDA
% Calculate the class belief measure Bel_B^lambda(d).
%
% The neighborhood relation is constructed according to Definition 4.1.
% Two samples are considered neighbors only when their absolute
% differences do not exceed lambda across all selected features.
%
% This corresponds to a Chebyshev-distance-based neighborhood
% relation over the selected feature subset.
%
% Inputs:
%   X: Input feature matrix.
%   y: Class labels.
%   feat_idx: Indices of the selected features.
%   lambda: Neighborhood threshold.
%
% Output:
%   bel_d: Class belief value associated with the feature subset.

    % Determine the number of samples
    n = size(X, 1);

    % Identify the distinct class labels
    classes = unique(y, 'stable');

    % Handle the special case of an empty feature subset
    if isempty(feat_idx)

        % An empty feature subset has full class belief only
        % when all samples belong to the same class
        if numel(classes) == 1
            bel_d = 1;
        else
            bel_d = 0;
        end

        return;
    end

    % Extract the selected feature subset
    Xsub = X(:, feat_idx);

    % Initialize the neighborhood relation matrix with logical true values
    R = true(n, n);

    % Construct the neighborhood relation using feature-wise
    % absolute differences, corresponding to a Chebyshev-distance
    % neighborhood over the selected features
    for f = 1:size(Xsub, 2)

        % Calculate pairwise absolute differences for the current feature
        dist_f = abs(Xsub(:, f) - Xsub(:, f)');

        % Intersect the current neighborhood relation with
        % the threshold condition of the current feature
        %
        % A sample pair remains related only if the condition
        % is satisfied across all processed features
        R = R & (dist_f <= lambda);
    end

    % Initialize the total cardinality of the class lower approximations
    total_lower = 0;

    % Calculate the lower approximation of each class
    for c = 1:numel(classes)

        % Identify samples belonging to the current class
        class_mask = (y == classes(c));

        % Identify samples whose neighborhoods are entirely
        % contained within the current class
        lower_mask = ~any(R(:, ~class_mask), 2);

        % Retain only samples belonging to the current class
        lower_mask = lower_mask & class_mask;

        % Accumulate the cardinality of the class lower approximation
        total_lower = total_lower + sum(lower_mask);
    end

    % Normalize the total lower approximation cardinality
    % by the number of training samples
    bel_d = total_lower / n;
end


%% ========================= 4. Gaussian-Based BPA Generation =========================
function BPA = Gaussian_BPA(K, A)
% GAUSSIAN_BPA
% A generalized extension of Xu's Gaussian-based BPA generation
% method, applicable to any K >= 2.
%
% Inputs:
%   K: Number of classes.
%   A: 1-by-K vector of Gaussian responses or normalized probabilities.
%
% Output:
%   BPA: 1-by-(2^K - 1) basic probability assignment vector.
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

    % Determine the number of nonempty subsets
    NN = 2^K - 1;

    % Initialize the BPA vector
    BPA = zeros(1, NN);

    % Sort responses in ascending order:
    % B(1) is the smallest and B(K) is the largest,
    % consistent with Xu's original implementation
    [B, index] = sort(A);     % B: 1-by-K, index: 1-by-K

    % Identify the two classes with the highest Gaussian responses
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

    % Perform final normalization to compensate for numerical errors
    sB = sum(BPA);

    if sB > 0
        BPA = BPA / sB;
    else
        BPA = ones(1, NN) / NN;
    end
end


%% ========================= Helper: Two-Element Subset Indexing =========================
function idx = pair_index(i, j, K)
% PAIR_INDEX
% Calculate the index of a two-element subset {i,j} in the BPA vector.
%
% This indexing convention is compatible with the original
% implementation for K = 3.
%
% Inputs:
%   i: First element of the two-element subset.
%   j: Second element of the two-element subset.
%   K: Cardinality of the frame of discernment.
%
% Output:
%   idx: Corresponding index in the BPA vector.
%
% Assumption:
%   1 <= i < j <= K
%
% Indexing convention:
%   1,...,K: Singleton subsets.
%   K+1,...,K+C(K,2): Two-element subsets in lexicographical order.

    % Initialize the offset among all two-element subsets
    combos_before = 0;

    % Count all two-element subsets whose first element
    % is smaller than i
    for a = 1:(i-1)
        combos_before = combos_before + (K - a);
    end

    % Count all two-element subsets whose first element is i
    % and whose second element is smaller than j
    combos_before = combos_before + (j - i - 1);

    % Return the corresponding focal element index
    idx = K + combos_before + 1;
end