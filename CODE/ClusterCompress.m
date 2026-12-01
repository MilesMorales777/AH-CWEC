function varargout = ClusterCompress(action, varargin)
% ================================================================
% ClusterCompress
%
% Agglomerative Hierarchical Cluster-Weighted Evidence Compression
% (AH-CWEC)
%
% Revised version:
% Independent inner-validation-based adaptive cluster selection.
%
% Usage:
%
%   model = ClusterCompress( ...
%       'train', X_train, y_train, means, stds, ...
%       K, mode, param_in, sim_mode);
%
%   B_cluster = ClusterCompress('compress', CBPA, model);
%
% Optional configuration:
%
%   model = ClusterCompress( ...
%       'train', X_train, y_train, means, stds, ...
%       K, mode, param_in, sim_mode, opts);
%
% Parameter description:
%
%   param_in:
%       [] or 'auto':
%           Automatically search within [1, num_features].
%
%       Positive integer:
%           Automatically search within [1, c_max].
%
%       Numeric threshold in [0, 1):
%           Fixed distance-threshold clustering.
%
%   opts:
%       opts.inner_ratio      = 0.20;
%       opts.max_eval_samples = 250;
%       opts.num_coarse_steps = 12;
%       opts.fine_radius      = 2;
%       opts.inner_seed       = [];
%
% Main revision:
%
%   1. Split the outer training fold into independent inner
%      training and validation subsets.
%
%   2. Estimate all candidate-model parameters exclusively
%      from the inner training subset.
%
%   3. Select the optimal cluster number using the independent
%      inner validation subset.
%
%   4. Refit the final model using the complete outer
%      training fold with the selected cluster number fixed.
%
%   5. Use average linkage, consistent with the manuscript.
%
% Dependencies:
%   Statistics and Machine Learning Toolbox
%   Gaussian_BPA.m (optional singleton-only fallback retained)
%   DS_matrix_combination.m
%
% ================================================================

    switch lower(action)

        case 'train'

            model = train_model_optimized(varargin{:});

            varargout{1} = model;

        case 'compress'

            B_cluster = compress_by_model(varargin{:});

            varargout{1} = B_cluster;

        otherwise

            error(['Unknown action. Use ''train'' ' ...
                   'or ''compress''.']);

    end

end


%% ================================================================
% 1. Training Stage
%% ================================================================

function model = train_model_optimized( ...
    X_train, y_train, means, stds, ...
    K, mode, param_in, sim_mode, opts)

    %% ------------------------------------------------------------
    % 1.1 Default arguments
    %% ------------------------------------------------------------

    if nargin < 6 || isempty(mode)

        mode = 'default';

    end

    if nargin < 7 || isempty(param_in)

        param_in = 'auto';

    end

    if nargin < 8 || isempty(sim_mode)

        sim_mode = 'exact';

    end

    if nargin < 9 || isempty(opts)

        opts = struct();

    end

    opts = initialize_options(opts);

    X_train = double(X_train);

    y_train = y_train(:);

    [n_train, num_features] = size(X_train);


    %% ------------------------------------------------------------
    % 1.2 Input validation
    %% ------------------------------------------------------------

    if n_train ~= numel(y_train)

        error('X_train and y_train have inconsistent sizes.');

    end

    if n_train < 1 || num_features < 1

        error('Training data must not be empty.');

    end

    if ~isscalar(K) || K < 2 || K ~= floor(K)

        error('K must be an integer greater than or equal to 2.');

    end

    if any(~isfinite(X_train(:)))

        error('X_train contains NaN or Inf values.');

    end

    if any(~ismember(y_train, 1:K))

        error('Training labels must be encoded as integers 1:K.');

    end

    for k = 1:K

        if ~any(y_train == k)

            error('Class %d is absent from the outer training fold.', k);

        end

    end


    %% ------------------------------------------------------------
    % 1.3 Parse clustering configuration
    %% ------------------------------------------------------------

    is_auto_search = false;

    c_max = num_features;

    fixed_threshold = [];

    if ischar(param_in) || isstring(param_in)

        if strcmpi(param_in, 'auto')

            is_auto_search = true;

            c_max = num_features;

        else

            error('Unsupported string parameter: %s', ...
                char(param_in));

        end

    elseif isnumeric(param_in) && ...
            isscalar(param_in) && ...
            isfinite(param_in)

        if param_in >= 1 && mod(param_in, 1) == 0

            % Positive integer:
            % adaptive search with an upper bound.

            is_auto_search = true;

            c_max = min(param_in, num_features);

        elseif param_in >= 0 && param_in < 1

            % Fixed distance threshold.

            fixed_threshold = param_in;

        else

            error('Invalid numeric param_in.');

        end

    else

        error('Invalid param_in.');

    end


    %% ------------------------------------------------------------
    % 1.4 Check required toolbox functions
    %% ------------------------------------------------------------

    if exist('linkage', 'file') ~= 2 || ...
       exist('squareform', 'file') ~= 2 || ...
       exist('cluster', 'file') ~= 2

        error(['ClusterCompress requires the Statistics ' ...
               'and Machine Learning Toolbox.']);

    end


    %% ------------------------------------------------------------
    % 1.5 Initialize validation information
    %% ------------------------------------------------------------

    validation_info = struct();

    validation_info.used = false;

    validation_info.method = 'none';

    validation_info.inner_ratio = opts.inner_ratio;

    validation_info.inner_seed = opts.inner_seed;

    validation_info.inner_train_size = 0;

    validation_info.inner_val_size = 0;

    validation_info.eval_size = 0;

    validation_info.inner_train_indices = [];

    validation_info.inner_val_indices = [];

    validation_info.eval_indices = [];

    validation_info.coarse_candidates = [];

    validation_info.coarse_scores = [];

    validation_info.fine_candidates = [];

    validation_info.fine_scores = [];

    validation_info.best_accuracy = NaN;

    validation_info.selected_c = NaN;

    validation_info.selection_time = 0;

    selected_c = [];


    %% ============================================================
    % 2. Independent Inner-Validation-Based Adaptive Search
    %% ============================================================

    if is_auto_search

        if c_max == 1

            % Only one possible configuration.
            % No model selection is necessary.

            selected_c = 1;

            validation_info.method = 'single-candidate';

            validation_info.selected_c = selected_c;

        else

            t_selection = tic;


            %% ----------------------------------------------------
            % 2.1 Preserve external random-number-generator state
            %% ----------------------------------------------------

            original_rng_state = rng;

            rng_cleanup = onCleanup( ...
                @() rng(original_rng_state));

            if ~isempty(opts.inner_seed)

                rng(opts.inner_seed, 'twister');

            end


            %% ----------------------------------------------------
            % 2.2 Independent stratified inner split
            %
            % Outer training fold:
            %   80% inner training
            %   20% inner validation
            %
            % Validation samples are excluded from all
            % candidate-model parameter estimation.
            %% ----------------------------------------------------

            [inner_train_idx, inner_val_idx] = ...
                stratified_inner_split( ...
                y_train, K, opts.inner_ratio);

            X_inner_train = X_train(inner_train_idx, :);

            y_inner_train = y_train(inner_train_idx);

            X_inner_val = X_train(inner_val_idx, :);

            y_inner_val = y_train(inner_val_idx);


            %% ----------------------------------------------------
            % 2.3 Explicit leakage checks
            %% ----------------------------------------------------

            assert( ...
                ~any(inner_train_idx & inner_val_idx), ...
                'Inner training and validation sets overlap.');

            assert( ...
                all(inner_train_idx | inner_val_idx), ...
                'The inner split does not cover all training data.');

            assert( ...
                ~isempty(X_inner_train), ...
                'Inner training set is empty.');

            assert( ...
                ~isempty(X_inner_val), ...
                'Inner validation set is empty.');

            for k = 1:K

                assert( ...
                    any(y_inner_train == k), ...
                    'A class is absent from inner training data.');

            end


            %% ----------------------------------------------------
            % 2.4 Estimate inner Gaussian parameters
            %
            % IMPORTANT:
            %
            % The externally supplied outer-fold means and stds
            % are NOT used during adaptive selection.
            %% ----------------------------------------------------

            [means_inner, stds_inner] = ...
                estimate_gaussian_params( ...
                X_inner_train, ...
                y_inner_train, ...
                K);


            %% ----------------------------------------------------
            % 2.5 Estimate inner reliability weights
            %
            % Retain the original Accuracy + Fisher mechanism.
            %
            % Only inner training samples are used.
            %% ----------------------------------------------------

            [~, ~, base_w_inner] = ...
                compute_feature_weights_fast( ...
                X_inner_train, ...
                y_inner_train, ...
                means_inner, ...
                stds_inner, ...
                K);


            %% ----------------------------------------------------
            % 2.6 Construct the inner linkage tree
            %
            % Kendall rank correlation
            % Dissimilarity = 1 - abs(Kendall)
            % Average linkage
            %
            % The inner validation samples are excluded.
            %% ----------------------------------------------------

            [Z_inner, ~] = ...
                build_linkage_tree(X_inner_train);


            %% ----------------------------------------------------
            % 2.7 Select evaluation samples
            %
            % The maximum evaluation size remains 250.
            %
            % Sampling is performed exclusively WITHIN the
            % independent inner validation subset.
            %% ----------------------------------------------------

            eval_indices = ...
                stratified_evaluation_indices( ...
                y_inner_val, ...
                K, ...
                opts.max_eval_samples);

            X_eval = X_inner_val(eval_indices, :);

            y_eval = y_inner_val(eval_indices);

            n_eval = numel(y_eval);


            %% ----------------------------------------------------
            % 2.8 Generate validation BPAs
            %
            % Validation observations are transformed using
            % Gaussian parameters estimated exclusively from
            % inner training samples.
            %% ----------------------------------------------------

            CBPA_eval = generate_evaluation_bpas( ...
                X_eval, ...
                means_inner, ...
                stds_inner, ...
                K);


            %% ----------------------------------------------------
            % 2.9 Coarse candidate generation
            %
            % Retain the original threshold-anchor mechanism.
            %% ----------------------------------------------------

            coarse_c_list = generate_coarse_candidates( ...
                Z_inner, ...
                num_features, ...
                c_max, ...
                opts.num_coarse_steps);

            coarse_scores = nan( ...
                1, numel(coarse_c_list));

            best_acc = -inf;

            best_c_coarse = coarse_c_list(1);

            best_c = best_c_coarse;


            %% ----------------------------------------------------
            % 2.10 Coarse search
            %% ----------------------------------------------------

            for t = 1:numel(coarse_c_list)

                c_target = coarse_c_list(t);

                temp_c_id = cut_tree_exact( ...
                    Z_inner, ...
                    num_features, ...
                    c_target);

                acc = evaluate_cluster_acc( ...
                    temp_c_id, ...
                    num_features, ...
                    base_w_inner, ...
                    n_eval, ...
                    CBPA_eval, ...
                    y_eval, ...
                    K);

                coarse_scores(t) = acc;

                if is_better_candidate( ...
                        acc, c_target, ...
                        best_acc, best_c)

                    best_acc = acc;

                    best_c = c_target;

                    best_c_coarse = c_target;

                end

            end


            %% ----------------------------------------------------
            % 2.11 Fine candidate generation
            %% ----------------------------------------------------

            fine_offsets = ...
                [-opts.fine_radius:-1, ...
                  1:opts.fine_radius];

            fine_list = ...
                best_c_coarse + fine_offsets;

            fine_list = fine_list( ...
                fine_list >= 1 & ...
                fine_list <= c_max);

            fine_list = setdiff( ...
                fine_list, ...
                coarse_c_list);

            fine_list = unique(fine_list);

            fine_scores = nan( ...
                1, numel(fine_list));


            %% ----------------------------------------------------
            % 2.12 Fine search
            %% ----------------------------------------------------

            for t = 1:numel(fine_list)

                c_target = fine_list(t);

                temp_c_id = cut_tree_exact( ...
                    Z_inner, ...
                    num_features, ...
                    c_target);

                acc = evaluate_cluster_acc( ...
                    temp_c_id, ...
                    num_features, ...
                    base_w_inner, ...
                    n_eval, ...
                    CBPA_eval, ...
                    y_eval, ...
                    K);

                fine_scores(t) = acc;

                if is_better_candidate( ...
                        acc, c_target, ...
                        best_acc, best_c)

                    best_acc = acc;

                    best_c = c_target;

                end

            end


            %% ----------------------------------------------------
            % 2.13 Record the selected cluster number
            %
            % Only the selected hyperparameter is transferred
            % to the final fitting stage.
            %
            % The inner clustering partition itself is not reused.
            %% ----------------------------------------------------

            selected_c = best_c;

            validation_info.used = true;

            validation_info.method = ...
                'stratified-inner-holdout';

            validation_info.inner_train_size = ...
                size(X_inner_train, 1);

            validation_info.inner_val_size = ...
                size(X_inner_val, 1);

            validation_info.eval_size = n_eval;

            validation_info.inner_train_indices = ...
                find(inner_train_idx);

            validation_info.inner_val_indices = ...
                find(inner_val_idx);

            % Convert validation-relative evaluation indices
            % into outer-training-relative indices.

            outer_val_indices = find(inner_val_idx);

            validation_info.eval_indices = ...
                outer_val_indices(eval_indices);

            validation_info.coarse_candidates = ...
                coarse_c_list;

            validation_info.coarse_scores = ...
                coarse_scores;

            validation_info.fine_candidates = ...
                fine_list;

            validation_info.fine_scores = ...
                fine_scores;

            validation_info.best_accuracy = best_acc;

            validation_info.selected_c = selected_c;

            validation_info.selection_time = ...
                toc(t_selection);


            %% ----------------------------------------------------
            % 2.14 Restore external RNG state
            %% ----------------------------------------------------

            clear rng_cleanup;

        end

    end


    %% ============================================================
    % 3. Final Model Refitting
    %
    % The selected cluster number is now fixed.
    %
    % Refit the final model using the complete outer training fold.
    %
    % The outer test fold is never accessed.
    %% ============================================================

    t_refit = tic;


    %% ------------------------------------------------------------
    % 3.1 Obtain final Gaussian parameters
    %
    % If supplied by the caller, means and stds must have been
    % estimated exclusively from the complete outer training fold.
    %% ------------------------------------------------------------

    if isempty(means) || isempty(stds)

        [means_final, stds_final] = ...
            estimate_gaussian_params( ...
            X_train, ...
            y_train, ...
            K);

    else

        if ~isequal(size(means), [K, num_features]) || ...
           ~isequal(size(stds), [K, num_features])

            error('Invalid dimensions of Gaussian parameters.');

        end

        means_final = double(means);

        stds_final = double(stds);

        if any(~isfinite(means_final(:)))

            error('Gaussian means contain NaN or Inf.');

        end

        invalid_sigma = ...
            ~isfinite(stds_final) | ...
            stds_final <= 1e-12;

        stds_final(invalid_sigma) = 1e-10;

    end


    %% ------------------------------------------------------------
    % 3.2 Re-estimate reliability weights
    %
    % All outer training samples can now be used because
    % adaptive hyperparameter selection has been completed.
    %% ------------------------------------------------------------

    [alpha_f, Q_f, base_w] = ...
        compute_feature_weights_fast( ...
        X_train, ...
        y_train, ...
        means_final, ...
        stds_final, ...
        K);


    %% ------------------------------------------------------------
    % 3.3 Reconstruct final linkage tree
    %% ------------------------------------------------------------

    [Z_final, Div_final] = ...
        build_linkage_tree(X_train);


    %% ------------------------------------------------------------
    % 3.4 Generate the final clustering partition
    %% ------------------------------------------------------------

    if num_features == 1

        cluster_id = 1;

        selected_c = 1;

    elseif is_auto_search

        cluster_id = cut_tree_exact( ...
            Z_final, ...
            num_features, ...
            selected_c);

    else

        % Fixed-threshold mode:
        % no adaptive validation or hyperparameter selection.

        if fixed_threshold == 0

            actual_c = num_features - ...
                sum(Z_final(:, 3) <= 0);

            cluster_id = cut_tree_exact( ...
                Z_final, ...
                num_features, ...
                actual_c);

        else

            cluster_id = cluster( ...
                Z_final, ...
                'criterion', 'distance', ...
                'cutoff', fixed_threshold);

        end

        selected_c = numel(unique(cluster_id));

    end

    cluster_id = relabel_clusters(cluster_id);

    final_c = max(cluster_id);


    %% ------------------------------------------------------------
    % 3.5 Construct cluster members and normalized weights
    %% ------------------------------------------------------------

    [members, cluster_w] = ...
        construct_cluster_weights( ...
        cluster_id, ...
        base_w, ...
        num_features);


    %% ------------------------------------------------------------
    % 3.6 Construct final model
    %% ------------------------------------------------------------

    model = struct();

    % Original model fields retained for compatibility.

    model.c          = final_c;

    model.param_used = param_in;

    model.cluster_id = cluster_id;

    model.members    = members;

    model.cluster_w  = cluster_w;

    model.base_w     = base_w;

    model.mode       = mode;

    model.K          = K;

    model.alpha_f    = alpha_f;

    model.Q_f        = Q_f;


    % Additional fields for the revised protocol.

    model.selected_c = selected_c;

    model.c_max = c_max;

    model.sim_mode = sim_mode;

    model.is_auto_search = is_auto_search;

    model.means = means_final;

    model.stds = stds_final;

    model.num_features = num_features;

    model.outer_train_size = n_train;

    model.linkage_method = 'average';

    model.correlation_type = 'Kendall';

    model.linkage_tree = Z_final;

    model.distance_matrix = Div_final;

    model.validation = validation_info;

    model.options = opts;

    model.inner_val_accuracy = ...
        validation_info.best_accuracy;

    model.inner_train_size = ...
        validation_info.inner_train_size;

    model.inner_val_size = ...
        validation_info.inner_val_size;

    model.selection_time = ...
        validation_info.selection_time;

    model.refit_time = toc(t_refit);


    %% ------------------------------------------------------------
    % 3.7 Final consistency checks
    %% ------------------------------------------------------------

    assert( ...
        numel(model.cluster_id) == num_features, ...
        'Invalid final cluster assignment.');

    assert( ...
        model.c == numel(model.members), ...
        'Invalid final cluster count.');

    if is_auto_search

        assert( ...
            model.c == model.selected_c, ...
            'Actual cluster count differs from selected count.');

    end

    for q = 1:model.c

        assert( ...
            abs(sum(model.cluster_w{q}) - 1) < 1e-10, ...
            'Invalid normalized cluster weights.');

    end

end


%% ================================================================
% 4. Initialize Options
%% ================================================================

function opts = initialize_options(opts)

    if ~isstruct(opts)

        error('opts must be a structure.');

    end

    if ~isfield(opts, 'inner_ratio') || ...
            isempty(opts.inner_ratio)

        opts.inner_ratio = 0.20;

    end

    if ~isfield(opts, 'max_eval_samples') || ...
            isempty(opts.max_eval_samples)

        opts.max_eval_samples = 250;

    end

    if ~isfield(opts, 'num_coarse_steps') || ...
            isempty(opts.num_coarse_steps)

        opts.num_coarse_steps = 12;

    end

    if ~isfield(opts, 'fine_radius') || ...
            isempty(opts.fine_radius)

        opts.fine_radius = 2;

    end

    if ~isfield(opts, 'inner_seed')

        opts.inner_seed = [];

    end


    %% Validate options

    validateattributes( ...
        opts.inner_ratio, ...
        {'numeric'}, ...
        {'scalar', 'real', 'finite', '>', 0, '<', 1});

    validateattributes( ...
        opts.max_eval_samples, ...
        {'numeric'}, ...
        {'scalar', 'integer', 'positive', 'finite'});

    validateattributes( ...
        opts.num_coarse_steps, ...
        {'numeric'}, ...
        {'scalar', 'integer', '>=', 2, 'finite'});

    validateattributes( ...
        opts.fine_radius, ...
        {'numeric'}, ...
        {'scalar', 'integer', 'nonnegative', 'finite'});

    if ~isempty(opts.inner_seed)

        validateattributes( ...
            opts.inner_seed, ...
            {'numeric'}, ...
            {'scalar', 'integer', 'nonnegative', ...
             'finite', '<=', 2^32-1});

    end

end


%% ================================================================
% 5. Independent Stratified Inner Split
%
% Each class is split separately to avoid missing classes
% in the inner training subset.
%
% Classes containing only one sample are retained in
% the inner training subset.
%% ================================================================

function [train_idx, val_idx] = ...
    stratified_inner_split(y, K, inner_ratio)

    y = y(:);

    N = numel(y);

    train_idx = false(N, 1);

    val_idx = false(N, 1);

    for k = 1:K

        idx_k = find(y == k);

        n_k = numel(idx_k);

        if n_k == 0

            error('Class %d is absent from training data.', k);

        end

        idx_k = idx_k(randperm(n_k));

        if n_k == 1

            % Retain the sole observation in training.

            train_idx(idx_k) = true;

            continue;

        end

        n_val_k = round(inner_ratio * n_k);

        n_val_k = max(1, n_val_k);

        % Retain at least two inner training observations
        % whenever the class contains at least three samples.

        if n_k >= 3

            n_val_k = min(n_val_k, n_k - 2);

        else

            n_val_k = 1;

        end

        val_idx(idx_k(1:n_val_k)) = true;

        train_idx(idx_k(n_val_k+1:end)) = true;

    end

    if ~any(val_idx)

        error(['Independent inner validation is impossible: ' ...
               'insufficient samples in the training fold.']);

    end

    if any(train_idx & val_idx)

        error('Inner training/validation overlap detected.');

    end

    if ~all(train_idx | val_idx)

        error('Incomplete inner data partition.');

    end

end


%% ================================================================
% 6. Stratified Evaluation Subsampling
%
% The input labels must belong to the independent
% inner validation subset.
%
% The number of evaluated observations never exceeds
% max_eval_samples.
%% ================================================================

function eval_indices = ...
    stratified_evaluation_indices( ...
    y_val, K, max_eval_samples)

    y_val = y_val(:);

    N = numel(y_val);

    if N == 0

        error('The validation subset is empty.');

    end

    if N <= max_eval_samples

        eval_indices = (1:N).';

        return;

    end

    target = min(N, max_eval_samples);

    class_counts = zeros(K, 1);

    for k = 1:K

        class_counts(k) = sum(y_val == k);

    end

    active_classes = find(class_counts > 0);

    if target < numel(active_classes)

        error(['max_eval_samples is smaller than the ' ...
               'number of represented validation classes.']);

    end


    %% Proportional allocation

    expected_counts = ...
        target * class_counts / N;

    allocated_counts = floor(expected_counts);

    allocated_counts(active_classes) = ...
        max(1, allocated_counts(active_classes));

    allocated_counts = min( ...
        allocated_counts, class_counts);


    %% Reduce excessive allocations

    while sum(allocated_counts) > target

        eligible = find(allocated_counts > 1);

        if isempty(eligible)

            error('Unable to allocate evaluation samples.');

        end

        excess = allocated_counts(eligible) - ...
            expected_counts(eligible);

        [~, pos] = max(excess);

        k = eligible(pos);

        allocated_counts(k) = ...
            allocated_counts(k) - 1;

    end


    %% Fill remaining allocations

    while sum(allocated_counts) < target

        eligible = find( ...
            allocated_counts < class_counts);

        if isempty(eligible)

            break;

        end

        deficit = expected_counts(eligible) - ...
            allocated_counts(eligible);

        [~, pos] = max(deficit);

        k = eligible(pos);

        allocated_counts(k) = ...
            allocated_counts(k) + 1;

    end


    %% Draw samples within validation classes

    eval_indices = zeros(target, 1);

    offset = 0;

    for k = 1:K

        n_select = allocated_counts(k);

        if n_select == 0

            continue;

        end

        idx_k = find(y_val == k);

        perm = randperm(numel(idx_k), n_select);

        selected = idx_k(perm);

        eval_indices( ...
            offset+1:offset+n_select) = selected(:);

        offset = offset + n_select;

    end

    eval_indices = eval_indices(1:offset);

    eval_indices = sort(eval_indices);

    assert( ...
        numel(eval_indices) <= max_eval_samples, ...
        'Evaluation sample limit exceeded.');

    assert( ...
        numel(unique(eval_indices)) == numel(eval_indices), ...
        'Duplicate validation evaluation indices.');

end


%% ================================================================
% 7. Gaussian Parameter Estimation
%
% All parameters are estimated exclusively from
% the supplied training subset.
%% ================================================================

function [means, stds] = ...
    estimate_gaussian_params(X, y, K)

    y = y(:);

    num_features = size(X, 2);

    means = zeros(K, num_features);

    stds = zeros(K, num_features);

    for k = 1:K

        X_k = X(y == k, :);

        if isempty(X_k)

            error('Class %d is absent during Gaussian fitting.', k);

        end

        means(k, :) = mean(X_k, 1);

        stds(k, :) = std(X_k, 0, 1);

        invalid_sigma = ...
            ~isfinite(stds(k, :)) | ...
            stds(k, :) <= 1e-12;

        stds(k, invalid_sigma) = 1e-10;

    end

    if any(~isfinite(means(:)))

        error('Invalid class-conditional Gaussian means.');

    end

end


%% ================================================================
% 8. Construct Hierarchical Linkage Tree
%
% Kendall rank correlation:
%
%   R(i,j) = Kendall(X_i, X_j)
%
% Dissimilarity:
%
%   Div(i,j) = 1 - abs(R(i,j))
%
% Linkage:
%
%   Average linkage
%
% Undefined correlations caused by constant features
% are replaced by zero.
%% ================================================================

function [Z, Div] = build_linkage_tree(X)

    num_features = size(X, 2);

    if num_features == 1

        Z = zeros(0, 3);

        Div = 0;

        return;

    end


    %% Kendall association matrix

    R = corr( ...
        X, ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');


    %% Handle undefined correlations

    R(~isfinite(R)) = 0;

    R = max(-1, min(1, R));

    % Enforce numerical symmetry.

    R = (R + R.') / 2;

    R(1:num_features+1:end) = 1;


    %% Correlation-based dissimilarity

    Div = 1 - abs(R);

    Div = max(0, min(1, Div));

    Div = (Div + Div.') / 2;

    Div(1:num_features+1:end) = 0;


    %% Agglomerative hierarchical clustering

    D_vec = squareform(Div);

    Z = linkage(D_vec, 'average');

end


%% ================================================================
% 9. Coarse Candidate Generation
%
% Retain the original threshold-anchor strategy.
%
% Explicitly include:
%   c = 1
%   c = c_max
%
% This ensures that both boundary configurations
% are considered during adaptive selection.
%% ================================================================

function coarse_c_list = ...
    generate_coarse_candidates( ...
    Z, num_features, c_max, num_coarse_steps)

    if num_features == 1 || c_max == 1

        coarse_c_list = 1;

        return;

    end


    %% Determine dendrogram threshold range

    if c_max >= num_features

        D_min = 0;

    else

        row_idx = max(1, num_features - c_max);

        D_min = Z(row_idx, 3);

    end

    D_max = Z(end, 3);

    if D_max < D_min

        D_max = D_min;

    end


    %% Uniform threshold anchors

    th_candidates = linspace( ...
        D_min, ...
        D_max, ...
        num_coarse_steps);

    th_candidates = max(th_candidates, 1e-5);

    coarse_c_list = zeros( ...
        1, num_coarse_steps);


    %% Convert threshold anchors into cluster counts

    for i = 1:num_coarse_steps

        threshold = th_candidates(i);

        n_merges = sum(Z(:, 3) <= threshold);

        c_current = num_features - n_merges;

        c_current = max(1, c_current);

        coarse_c_list(i) = c_current;

    end


    %% Remove invalid and duplicate candidates

    coarse_c_list = coarse_c_list( ...
        coarse_c_list >= 1 & ...
        coarse_c_list <= c_max);

    % Explicit boundary candidates.

    coarse_c_list = unique( ...
        [1, coarse_c_list, c_max]);

end


%% ================================================================
% 10. Exact-Count Dendrogram Cutting
%
% MATLAB cluster(...,'maxclust',c) may return fewer
% than c clusters when linkage distances are tied.
%
% This function executes exactly num_features-c merges,
% guaranteeing that the returned partition contains
% exactly c nonempty clusters.
%% ================================================================

function cluster_id = ...
    cut_tree_exact(Z, num_features, c_target)

    c_target = round(c_target);

    if c_target < 1 || c_target > num_features

        error('Requested cluster number is out of range.');

    end

    if num_features == 1

        cluster_id = 1;

        return;

    end

    if c_target == num_features

        cluster_id = (1:num_features).';

        return;

    end

    if c_target == 1

        cluster_id = ones(num_features, 1);

        return;

    end


    %% Disjoint-set representation

    parent = (1:num_features).';

    tree_rep = zeros(2*num_features-1, 1);

    tree_rep(1:num_features) = ...
        (1:num_features).';


    %% Execute exactly the required number of merges

    n_merges = num_features - c_target;

    for r = 1:n_merges

        left_node = Z(r, 1);

        right_node = Z(r, 2);

        root_left = find_root( ...
            parent, tree_rep(left_node));

        root_right = find_root( ...
            parent, tree_rep(right_node));

        if root_left ~= root_right

            % Deterministic root selection.

            root_new = min(root_left, root_right);

            root_old = max(root_left, root_right);

            parent(root_old) = root_new;

        else

            root_new = root_left;

        end

        tree_rep(num_features+r) = root_new;

    end


    %% Extract final cluster assignments

    root_ids = zeros(num_features, 1);

    for i = 1:num_features

        root_ids(i) = find_root(parent, i);

    end

    cluster_id = relabel_clusters(root_ids);

    assert( ...
        max(cluster_id) == c_target, ...
        'Exact dendrogram cutting failed.');

end


%% ================================================================
% 11. Find Disjoint-Set Root
%% ================================================================

function root = find_root(parent, node)

    root = node;

    while parent(root) ~= root

        root = parent(root);

    end

end


%% ================================================================
% 12. Relabel Clusters
%
% Convert arbitrary labels into consecutive labels:
%   1, 2, ..., c
%% ================================================================

function cluster_id = relabel_clusters(cluster_id)

    cluster_id = cluster_id(:);

    labels = unique(cluster_id, 'stable');

    new_id = zeros(size(cluster_id));

    for i = 1:numel(labels)

        new_id(cluster_id == labels(i)) = i;

    end

    cluster_id = new_id;

end


%% ================================================================
% 13. Generate Evaluation BPAs
%
% The Gaussian parameters supplied to this function
% must be estimated from the corresponding training subset.
%% ================================================================

function CBPA_eval = generate_evaluation_bpas( ...
    X_eval, means, stds, K)

    [n_eval, num_features] = size(X_eval);

    nF = 2^K - 1;

    CBPA_eval = cell(n_eval, 1);

    has_gaussian_bpa = ...
        exist('Gaussian_BPA', 'file') ~= 0;

    for i = 1:n_eval

        x = X_eval(i, :);

        temp = zeros(num_features, nF);

        for f = 1:num_features

            scores = zeros(1, K);

            for k = 1:K

                scores(k) = normpdf( ...
                    x(f), ...
                    means(k, f), ...
                    stds(k, f));

            end

            score_sum = sum(scores);


            %% Match the outer-test BPA generation protocol

            if ~isfinite(score_sum) || ...
                    score_sum <= 1e-12

                probs = ones(1, K) / K;

            else

                probs = scores / score_sum;

            end


            %% Generate BPA

            if has_gaussian_bpa

                bpa = Gaussian_BPA(K, probs);

            else

                % Retain the original singleton-only fallback.

                bpa = zeros(1, nF);

                bpa(1:K) = probs;

            end

            bpa = reshape(bpa, 1, []);

            if numel(bpa) ~= nF

                error('Gaussian_BPA returned an invalid BPA size.');

            end

            temp(f, :) = normalize_bba(bpa);

        end

        CBPA_eval{i} = temp;

    end

end


%% ================================================================
% 14. Original Reliability Weight Estimation
%
% The original Accuracy + Fisher mechanism is retained
% in this revision.
%
% IMPORTANT:
%   alpha_f is still resubstitution accuracy.
%
% This is intentional because the present revision focuses
% on Major Concern 2 rather than Major Concern 3.
%% ================================================================

function [alpha_f, Q_f, base_w] = ...
    compute_feature_weights_fast( ...
    X_train, y_train, means, stds, K)

    [n_train, num_features] = size(X_train);

    y_train = y_train(:);

    stds = max(stds, 1e-12);


    %% ------------------------------------------------------------
    % 14.1 Individual classification accuracy
    %% ------------------------------------------------------------

    best_logp = -inf(n_train, num_features);

    preds = ones( ...
        n_train, num_features, 'uint16');

    log_const = -0.5 * log(2*pi);

    for c = 1:K

        sigma = stds(c, :);

        Z = (X_train - means(c, :)) ./ sigma;

        logp = ...
            -0.5 .* (Z.^2) ...
            - log(sigma) ...
            + log_const;

        mask = logp > best_logp;

        best_logp(mask) = logp(mask);

        preds(mask) = uint16(c);

    end

    alpha_f = mean( ...
        preds == uint16(y_train), ...
        1).';


    %% ------------------------------------------------------------
    % 14.2 Fisher-inspired discriminability
    %% ------------------------------------------------------------

    mu_global = mean(means, 1);

    sb = sum( ...
        (means - mu_global).^2, ...
        1);

    sw = max( ...
        sum(stds.^2, 1), ...
        1e-12);

    Q_f = (sb ./ sw).';


    %% ------------------------------------------------------------
    % 14.3 Normalize Fisher scores
    %% ------------------------------------------------------------

    qmin = min(Q_f);

    qmax = max(Q_f);

    if qmax > qmin

        Q_f = ...
            (Q_f - qmin) / ...
            (qmax - qmin);

    else

        Q_f = ones(size(Q_f));

    end


    %% ------------------------------------------------------------
    % 14.4 Joint reliability weights
    %% ------------------------------------------------------------

    base_w = ...
        (alpha_f + 1e-6) .* ...
        (Q_f + 1e-6);

end


%% ================================================================
% 15. Construct Cluster Members and Local Weights
%% ================================================================

function [members, cluster_w] = ...
    construct_cluster_weights( ...
    cluster_id, base_w, num_features)

    cluster_id = relabel_clusters(cluster_id);

    base_w = base_w(:);

    final_c = max(cluster_id);

    members = accumarray( ...
        cluster_id, ...
        (1:num_features).', ...
        [final_c, 1], ...
        @(v) {v}, ...
        {[]});

    cluster_w = cell(final_c, 1);

    for r = 1:final_c

        idx = members{r};

        if isempty(idx)

            error('Unexpected empty cluster.');

        end

        w = base_w(idx);

        s = sum(w);

        if ~isfinite(s) || s <= 1e-12

            w = ones(numel(idx), 1) / ...
                numel(idx);

        else

            w = w / s;

        end

        cluster_w{r} = w(:);

    end

end


%% ================================================================
% 16. Candidate Evaluation on Independent Validation Data
%% ================================================================

function acc = evaluate_cluster_acc( ...
    temp_c_id, ...
    num_features, ...
    base_w, ...
    n_eval, ...
    CBPA_eval, ...
    y_eval, ...
    K)

    temp_c_id = relabel_clusters(temp_c_id);

    [temp_mem, temp_w] = ...
        construct_cluster_weights( ...
        temp_c_id, ...
        base_w, ...
        num_features);

    temp_model = struct();

    temp_model.c = max(temp_c_id);

    temp_model.members = temp_mem;

    temp_model.cluster_w = temp_w;

    correct = 0;

    for idx = 1:n_eval

        M_comp = compress_by_model( ...
            CBPA_eval{idx}, ...
            temp_model);

        pred = fuse_and_predict_internal( ...
            M_comp, K);

        if pred == y_eval(idx)

            correct = correct + 1;

        end

    end

    acc = correct / n_eval;

end


%% ================================================================
% 17. Deterministic Candidate Comparison
%
% Primary criterion:
%   Higher validation accuracy.
%
% Tie-breaking criterion:
%   Smaller cluster count.
%
% If two configurations achieve the same accuracy,
% prefer stronger redundancy compression.
%% ================================================================

function flag = is_better_candidate( ...
    acc, c_target, best_acc, best_c)

    tol = 1e-12;

    if ~isfinite(acc)

        flag = false;

        return;

    end

    if acc > best_acc + tol

        flag = true;

    elseif abs(acc - best_acc) <= tol && ...
            c_target < best_c

        flag = true;

    else

        flag = false;

    end

end


%% ================================================================
% 18. Evidence Compression Stage
%
% Weighted soft compression:
%
%   m_q(A) = sum_v w_vq * m_v(A)
%
% The original compression mechanism is unchanged.
%% ================================================================

function B_cluster = compress_by_model(CBPA, model)

    c = model.c;

    members = model.members;

    cluster_w = model.cluster_w;

    [num_features, nF] = size(CBPA);

    if isfield(model, 'num_features')

        if num_features ~= model.num_features

            error(['The number of input BPAs differs from ' ...
                   'the trained feature dimension.']);

        end

    end

    B_cluster = zeros(c, nF);

    for r = 1:c

        idx = members{r};

        if isempty(idx)

            % Vacuous BPA for unexpected empty clusters.

            B_cluster(r, end) = 1;

            continue;

        end

        w = cluster_w{r};

        w = w(:);

        if numel(w) ~= numel(idx)

            error('Cluster members and weights are inconsistent.');

        end

        B_cluster(r, :) = ...
            w.' * CBPA(idx, :);

        B_cluster(r, :) = ...
            normalize_bba(B_cluster(r, :));

    end

end


%% ================================================================
% 19. BPA Normalization
%% ================================================================

function m = normalize_bba(m)

    m = reshape(m, 1, []);

    m = max(m, 0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m)) / numel(m);

    else

        m = m / s;

    end

end


%% ================================================================
% 20. Dempster Fusion and Classification
%
% The original inter-cluster Dempster combination
% mechanism is retained.
%% ================================================================

function pred = fuse_and_predict_internal(M, K)

    if isempty(M)

        error('No evidence is available for fusion.');

    end

    comb = M(1, :);

    for k_idx = 2:size(M, 1)

        comb = DS_matrix_combination( ...
            K, ...
            comb, ...
            M(k_idx, :));

    end

    comb = normalize_bba(comb);

    betP = bpa_to_ppt_internal(comb, K);

    [~, pred] = max(betP);

end


%% ================================================================
% 21. Pignistic Probability Transformation
%
% Focal elements are ordered by increasing cardinality:
%
%   Singletons
%   Two-element subsets
%   ...
%   Universal set
%% ================================================================

function betP = bpa_to_ppt_internal(m, K)

    nF = 2^K - 1;

    m = reshape(m, 1, []);

    if numel(m) ~= nF

        error('Invalid BPA size in pignistic transformation.');

    end

    subset_matrix = zeros(nF, K);

    idx = 1;

    for c = 1:K

        comb = nchoosek(1:K, c);

        for i = 1:size(comb, 1)

            subset_matrix( ...
                idx, comb(i, :)) = 1;

            idx = idx + 1;

        end

    end

    betP = zeros(1, K);

    for i = 1:nF

        card = sum(subset_matrix(i, :));

        if card > 0 && m(i) > 0

            for k = 1:K

                if subset_matrix(i, k) == 1

                    betP(k) = ...
                        betP(k) + m(i)/card;

                end

            end

        end

    end

end