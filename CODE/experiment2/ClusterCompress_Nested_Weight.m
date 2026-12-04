function varargout = ClusterCompress_Nested_Weight(action, varargin)
% ================================================================
% ClusterCompress_Nested_Weight.m
%
% AH-CWEC with nested cluster selection and alternative weighting.
%
% Weight configurations:
%   W0: Resubstitution Accuracy + Original Fisher
%   W1: OOF Accuracy + Original Fisher
%   W2: OOF Balanced Accuracy + Original Fisher
%   W3: OOF Balanced Accuracy + Sample-weighted Fisher
%   W4: OOF Balanced Accuracy + Mutual Information
%
% Usage:
%
% model = ClusterCompress_Nested_Weight( ...
%     'train', X_train, y_train, means, stds, K, ...
%     mode, 'auto', sim_mode, opts);
%
% B_cluster = ClusterCompress_Nested_Weight( ...
%     'compress', CBPA, model);
%
% Dependencies:
%   Gaussian_BPA.m
%   DS_matrix_combination.m
%   Statistics and Machine Learning Toolbox
% ================================================================

    switch lower(action)

        case 'train'

            varargout{1} = train_model(varargin{:});

        case 'compress'

            varargout{1} = compress_by_model(varargin{:});

        otherwise

            error('Unknown action: %s', action);

    end

end


%% ================================================================
% 1. Nested Model Training
%% ================================================================

function model = train_model( ...
    X_train, y_train, means, stds, K, ...
    mode, param_in, sim_mode, opts)

    total_timer = tic;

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

    opts = set_default_options(opts);

    X_train = double(X_train);
    y_train = double(y_train(:));

    [N, d] = size(X_train);

    assert(N == numel(y_train), ...
        'Feature and label dimensions differ.');

    assert(all(isfinite(X_train(:))), ...
        'Training data contains NaN or Inf.');

    assert(all(ismember(y_train, 1:K)), ...
        'Class labels must belong to 1:K.');

    counts = accumarray(y_train, 1, [K, 1]);

    assert(all(counts > 0), ...
        'A class is missing from training data.');

    assert(strcmpi(sim_mode, 'exact'), ...
        'This experiment supports exact Kendall clustering only.');

    %% Determine maximum feasible cluster count

    if ischar(param_in) || isstring(param_in)

        assert(strcmpi(param_in, 'auto'), ...
            'Unknown cluster parameter.');

        c_max = d;

    elseif isnumeric(param_in) && isscalar(param_in)

        assert(isfinite(param_in) && ...
               param_in >= 1 && ...
               param_in == floor(param_in), ...
            'c_max must be a positive integer.');

        c_max = min(param_in, d);

    else

        error('Invalid cluster parameter.');

    end

    %% Preserve external random state

    original_rng = rng;

    rng_cleanup = onCleanup(@() rng(original_rng));

    if isempty(opts.inner_seed)
        opts.inner_seed = 2026;
    end

    if isempty(opts.reliability_seed)
        opts.reliability_seed = opts.inner_seed + 50000;
    end

    rng(opts.inner_seed, 'twister');

    %% Initialize validation records

    L = opts.inner_folds;

    validation = struct();

    validation.used = false;
    validation.method = 'nested-cross-validation';
    validation.inner_seed = opts.inner_seed;
    validation.inner_folds = L;

    validation.inner_train_indices = {};
    validation.inner_val_indices = {};
    validation.eval_indices = {};

    validation.inner_train_size = [];
    validation.inner_val_size = [];
    validation.eval_size = [];

    validation.coarse_candidates = [];
    validation.coarse_scores = [];

    validation.fine_candidates = [];
    validation.fine_scores = [];

    validation.inner_weight_diagnostics = {};

    validation.best_accuracy = NaN;
    validation.selected_c = 1;

    validation.independent_validation = true;
    validation.overlap_size = 0;

    validation.selection_time = 0;

    %% ============================================================
    % 2. Independent Nested Cluster Selection
    %% ============================================================

    selection_timer = tic;

    if c_max > 1

        assert(all(counts >= L), ...
            'Insufficient samples for inner K-fold CV.');

        validation.used = true;

        inner_cv = cvpartition(y_train, ...
            'KFold', L);

        inner_models = cell(L, 1);

        validation.inner_train_indices = cell(L, 1);
        validation.inner_val_indices = cell(L, 1);
        validation.eval_indices = cell(L, 1);

        validation.inner_train_size = zeros(L, 1);
        validation.inner_val_size = zeros(L, 1);
        validation.eval_size = zeros(L, 1);

        validation.inner_weight_diagnostics = cell(L, 1);

        coarse_candidates = [];

        %% 2.1 Construct independent inner-fold models

        for l = 1:L

            tr = find(training(inner_cv, l));
            va = find(test(inner_cv, l));

            assert(isempty(intersect(tr, va)), ...
                'Inner training/validation overlap.');

            X_inner = X_train(tr, :);
            y_inner = y_train(tr);

            %% Select evaluation samples exclusively from validation

            rng(opts.inner_seed + 1000 + l, 'twister');

            local_eval = stratified_subsample( ...
                y_train(va), opts.max_eval_samples);

            ev = va(local_eval);

            %% Estimate Gaussian parameters using inner training only

            [mu_inner, sigma_inner] = ...
                estimate_gaussian(X_inner, y_inner, K);

            %% Estimate feature weights using inner training only

            reliability_seed = ...
                opts.reliability_seed + l;

            [base_w, diagnostics] = ...
                compute_feature_weights( ...
                    X_inner, y_inner, ...
                    mu_inner, sigma_inner, K, ...
                    opts, reliability_seed);

            %% Construct Kendall hierarchical clustering tree

            Z_inner = build_kendall_tree(X_inner);

            %% Generate independent validation BPAs

            CBPA_eval = generate_bpas( ...
                X_train(ev, :), ...
                mu_inner, sigma_inner, K);

            inner_models{l} = struct( ...
                'Z', Z_inner, ...
                'base_w', base_w, ...
                'CBPA', {CBPA_eval}, ...
                'y_eval', y_train(ev));

            %% Collect coarse cluster-count candidates

            candidates_l = get_coarse_candidates( ...
                Z_inner, d, c_max, ...
                opts.num_coarse_steps);

            coarse_candidates = [ ...
                coarse_candidates; candidates_l(:)];

            %% Store audit information

            validation.inner_train_indices{l} = tr;
            validation.inner_val_indices{l} = va;
            validation.eval_indices{l} = ev;

            validation.inner_train_size(l) = numel(tr);
            validation.inner_val_size(l) = numel(va);
            validation.eval_size(l) = numel(ev);

            validation.inner_weight_diagnostics{l} = ...
                diagnostics;

        end

        %% 2.2 Coarse Search

        coarse_candidates = unique( ...
            [1; coarse_candidates; c_max]);

        coarse_candidates = coarse_candidates( ...
            coarse_candidates >= 1 & ...
            coarse_candidates <= c_max);

        coarse_scores = zeros(size(coarse_candidates));

        for i = 1:numel(coarse_candidates)

            coarse_scores(i) = evaluate_candidate( ...
                coarse_candidates(i), ...
                inner_models, d, K);

        end

        [best_c, best_acc] = select_best_candidate( ...
            coarse_candidates, coarse_scores);

        %% 2.3 Fine Search

        fine_candidates = ...
            (max(1, best_c-opts.fine_radius): ...
             min(c_max, best_c+opts.fine_radius)).';

        fine_candidates = setdiff( ...
            fine_candidates, coarse_candidates);

        fine_scores = zeros(size(fine_candidates));

        for i = 1:numel(fine_candidates)

            fine_scores(i) = evaluate_candidate( ...
                fine_candidates(i), ...
                inner_models, d, K);

        end

        %% Select the best configuration

        all_candidates = [
            coarse_candidates(:)
            fine_candidates(:)
        ];

        all_scores = [
            coarse_scores(:)
            fine_scores(:)
        ];

        [best_c, best_acc] = select_best_candidate( ...
            all_candidates, all_scores);

        %% Store complete selection records

        validation.coarse_candidates = coarse_candidates;
        validation.coarse_scores = coarse_scores;

        validation.fine_candidates = fine_candidates;
        validation.fine_scores = fine_scores;

        validation.best_accuracy = best_acc;
        validation.selected_c = best_c;

    else

        % A single feasible cluster does not require inner search.

        best_c = 1;
        best_acc = NaN;

    end

    selection_time = toc(selection_timer);

    validation.selection_time = selection_time;

    %% ============================================================
    % 3. Refit Final Model on Complete Outer Training Data
    %% ============================================================

    refit_timer = tic;

    if isempty(means) || isempty(stds)

        [means, stds] = estimate_gaussian( ...
            X_train, y_train, K);

    end

    assert(isequal(size(means), [K, d]), ...
        'Invalid Gaussian mean dimensions.');

    assert(isequal(size(stds), [K, d]), ...
        'Invalid Gaussian std dimensions.');

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

    %% Re-estimate final feature weights

    final_seed = opts.reliability_seed;

    [base_w, diagnostics] = compute_feature_weights( ...
        X_train, y_train, ...
        means, stds, K, opts, final_seed);

    %% Rebuild clustering tree on complete outer training data

    Z_final = build_kendall_tree(X_train);

    cluster_id = cut_tree_exact(Z_final, d, best_c);

    model = build_cluster_model( ...
        cluster_id, base_w, K);

    %% Store final model

    model.selected_c = best_c;
    model.c_max = c_max;

    model.mode = mode;
    model.sim_mode = sim_mode;
    model.param_used = param_in;

    model.is_auto_search = c_max > 1;

    model.means = means;
    model.stds = stds;

    model.num_features = d;
    model.outer_train_size = N;

    model.alpha_f = diagnostics.alpha_f;
    model.Q_f = diagnostics.Q_f;
    model.Q_raw = diagnostics.Q_raw;
    model.base_w = base_w;

    model.weight_mode = opts.weight_mode;
    model.weight_diagnostics = diagnostics;

    model.resub_accuracy = diagnostics.resub_accuracy;
    model.oof_accuracy = diagnostics.oof_accuracy;
    model.oof_balanced_accuracy = ...
        diagnostics.oof_balanced_accuracy;

    model.correlation_type = 'Kendall';
    model.linkage_method = 'average';

    model.validation = validation;

    model.validation_protocol = ...
        'nested-cross-validation';

    model.inner_val_accuracy = best_acc;

    if validation.used

        model.inner_train_size = ...
            mean(validation.inner_train_size);

        model.inner_val_size = ...
            mean(validation.inner_val_size);

    else

        model.inner_train_size = NaN;
        model.inner_val_size = NaN;

    end

    model.options = opts;

    model.selection_time = selection_time;
    model.refit_time = toc(refit_timer);

    model.total_internal_time = toc(total_timer);

end


%% ================================================================
% 4. Default Options
%% ================================================================

function opts = set_default_options(opts)

    defaults = struct( ...
        'weight_mode', 'W0', ...
        'inner_folds', 3, ...
        'reliability_folds', 3, ...
        'max_eval_samples', 250, ...
        'num_coarse_steps', 12, ...
        'fine_radius', 2, ...
        'inner_seed', [], ...
        'reliability_seed', []);

    names = fieldnames(defaults);

    for i = 1:numel(names)

        name = names{i};

        if ~isfield(opts, name) || isempty(opts.(name))
            opts.(name) = defaults.(name);
        end

    end

    opts.weight_mode = upper(char(opts.weight_mode));

    assert(ismember(opts.weight_mode, ...
        {'W0', 'W1', 'W2', 'W3', 'W4'}), ...
        'Invalid weight_mode.');

    assert(opts.inner_folds >= 2 && ...
        opts.inner_folds == floor(opts.inner_folds), ...
        'Invalid inner_folds.');

    assert(opts.reliability_folds >= 2 && ...
        opts.reliability_folds == ...
        floor(opts.reliability_folds), ...
        'Invalid reliability_folds.');

    assert(opts.max_eval_samples >= 1 && ...
        opts.max_eval_samples == ...
        floor(opts.max_eval_samples), ...
        'Invalid evaluation sample limit.');

    assert(opts.num_coarse_steps >= 2 && ...
        opts.num_coarse_steps == ...
        floor(opts.num_coarse_steps), ...
        'Invalid number of coarse anchors.');

    assert(opts.fine_radius >= 0 && ...
        opts.fine_radius == floor(opts.fine_radius), ...
        'Invalid fine search radius.');

end


%% ================================================================
% 5. Feature Reliability and Discriminability Estimation
%% ================================================================

function [base_w, info] = compute_feature_weights( ...
    X, y, means, stds, K, opts, seed)

    weight_timer = tic;

    y = y(:);

    [N, d] = size(X);

    epsilon0 = 1e-12;
    epsilon1 = 1e-6;

    weight_mode = opts.weight_mode;

    %% 5.1 Resubstitution Accuracy

    pred_resub = predict_individual_features( ...
        X, means, stds, K);

    correct_resub = pred_resub == y;

    alpha_resub = mean(correct_resub, 1).';

    %% 5.2 OOF Accuracy and OOF Balanced Accuracy

    alpha_oof = nan(d, 1);
    alpha_oof_ba = nan(d, 1);

    actual_oof_folds = 0;
    oof_assignment = [];

    if ~strcmp(weight_mode, 'W0')

        [alpha_oof, alpha_oof_ba, ...
            actual_oof_folds, oof_assignment] = ...
            compute_oof_accuracy( ...
                X, y, K, ...
                opts.reliability_folds, seed);

    end

    %% 5.3 Select reliability measure

    switch weight_mode

        case 'W0'

            alpha_f = alpha_resub;

        case 'W1'

            alpha_f = alpha_oof;

        case {'W2', 'W3', 'W4'}

            alpha_f = alpha_oof_ba;

    end

    %% 5.4 Calculate discriminability measure

    switch weight_mode

        %% Original Fisher

        case {'W0', 'W1', 'W2'}

            mu_global = mean(means, 1);

            S_B = sum( ...
                (means-mu_global).^2, 1);

            S_W = sum(stds.^2, 1);

            Q_raw = ( ...
                S_B./max(S_W, epsilon0)).';

        %% Sample-weighted Fisher

        case 'W3'

            class_counts = accumarray( ...
                y, 1, [K, 1]);

            p = class_counts/N;

            mu_global = p.'*means;

            S_B = sum( ...
                p.*(means-mu_global).^2, 1);

            S_W = sum( ...
                p.*stds.^2, 1);

            % Apply the same denominator safeguard.
            Q_raw = ( ...
                S_B./max(S_W, epsilon0)).';

        %% Mutual Information

        case 'W4'

            Q_raw = zeros(d, 1);

            for f = 1:d

                Q_raw(f) = calc_mutual_information( ...
                    X(:, f), y);

            end

    end

    %% 5.5 Min-Max normalization

    assert(all(isfinite(Q_raw)), ...
        'Nonfinite discriminability scores.');

    Q_min = min(Q_raw);
    Q_max = max(Q_raw);

    if Q_max > Q_min

        Q_f = (Q_raw-Q_min)/(Q_max-Q_min);

    else

        Q_f = ones(d, 1);

    end

    %% 5.6 Joint feature weights

    base_w = ...
        (alpha_f+epsilon1).* ...
        (Q_f+epsilon1);

    assert(all(isfinite(base_w)) && ...
           all(base_w >= 0), ...
        'Invalid feature reliability weights.');

    %% 5.7 Diagnostic information

    w = base_w/sum(base_w);

    sorted_w = sort(w, 'descend');

    info = struct();

    info.weight_mode = weight_mode;

    info.alpha_f = alpha_f;
    info.Q_f = Q_f;
    info.Q_raw = Q_raw;

    info.base_w = base_w;
    info.normalized_weights = w;

    info.resub_accuracy = alpha_resub;
    info.oof_accuracy = alpha_oof;
    info.oof_balanced_accuracy = alpha_oof_ba;

    info.resub_oof_gap = alpha_resub-alpha_oof;

    info.actual_oof_folds = actual_oof_folds;
    info.oof_assignment = oof_assignment;

    info.reliability_seed = seed;

    if d > 1

        info.weight_entropy = ...
            -sum(w.*log(max(w, realmin)))/log(d);

    else

        info.weight_entropy = 0;

    end

    info.effective_features = 1/sum(w.^2);

    info.top1_weight = sorted_w(1);

    info.top3_weight = ...
        sum(sorted_w(1:min(3, d)));

    info.top5_weight = ...
        sum(sorted_w(1:min(5, d)));

    info.weight_time = toc(weight_timer);

end


%% ================================================================
% 6. Independent OOF Reliability Estimation
%% ================================================================

function [alpha_acc, alpha_ba, L, assignment] = ...
    compute_oof_accuracy(X, y, K, requested_folds, seed)

    y = y(:);

    [N, d] = size(X);

    class_counts = accumarray(y, 1, [K, 1]);

    % Reduce the number of folds when necessary.

    L = min(requested_folds, min(class_counts));

    assert(L >= 2, ...
        ['Insufficient class samples for independent ' ...
         'OOF reliability estimation.']);

    %% Preserve the caller's random state

    old_rng = rng;

    cleanup = onCleanup(@() rng(old_rng));

    rng(seed, 'twister');

    cv = cvpartition(y, 'KFold', L);

    pred_oof = zeros(N, d);

    assignment = zeros(N, 1);

    %% Independent Gaussian fitting and prediction

    for l = 1:L

        tr = training(cv, l);
        va = test(cv, l);

        assert(~any(tr & va), ...
            'OOF training/validation overlap.');

        [mu, sigma] = estimate_gaussian( ...
            X(tr, :), y(tr), K);

        pred_oof(va, :) = ...
            predict_individual_features( ...
                X(va, :), mu, sigma, K);

        assignment(va) = l;

    end

    assert(all(assignment > 0), ...
        'Incomplete OOF predictions.');

    assert(all(pred_oof(:) >= 1 & ...
               pred_oof(:) <= K), ...
        'Invalid OOF predicted labels.');

    %% Ordinary OOF Accuracy

    correct = pred_oof == y;

    alpha_acc = mean(correct, 1).';

    %% OOF Balanced Accuracy

    class_recall = zeros(K, d);

    for k = 1:K

        idx = y == k;

        class_recall(k, :) = ...
            mean(correct(idx, :), 1);

    end

    alpha_ba = mean(class_recall, 1).';

end


%% ================================================================
% 7. Gaussian Parameter Estimation
%% ================================================================

function [means, stds] = estimate_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);
    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        assert(~isempty(Xk), ...
            'Class %d is absent from the fitting data.', k);

        means(k, :) = mean(Xk, 1);

        stds(k, :) = std(Xk, 0, 1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% ================================================================
% 8. Individual Gaussian Feature Classification
%
% Log-density implementation to avoid numerical underflow.
% No class-prior weighting is introduced.
%% ================================================================

function predictions = predict_individual_features( ...
    X, means, stds, K)

    [N, d] = size(X);

    predictions = ones(N, d);

    best_score = -inf(N, d);

    for k = 1:K

        mu = means(k, :);
        sigma = stds(k, :);

        log_pdf = ...
            -log(sigma) ...
            -0.5*log(2*pi) ...
            -0.5*((X-mu)./sigma).^2;

        better = log_pdf > best_score;

        predictions(better) = k;

        best_score(better) = log_pdf(better);

    end

end


%% ================================================================
% 9. Mutual Information
%
% Original equal-width binning mechanism:
%   Number of bins = 10
%   Logarithm base = 2
%
% Consistent with ClusterCompressA_Kendall_MI.m.
%% ================================================================

function mi = calc_mutual_information(x, y)

    x = x(:);
    y = y(:);

    num_bins = 10;

    n = numel(x);

    if max(x) == min(x)

        mi = 0;
        return;

    end

    edges = linspace( ...
        min(x)-eps, max(x)+eps, num_bins+1);

    [~, x_bin] = histc(x, edges);

    % Include observations exactly on the final boundary.
    x_bin(x_bin == num_bins+1) = num_bins;

    assert(all(x_bin >= 1 & x_bin <= num_bins), ...
        'Invalid MI bin assignment.');

    y_unique = unique(y);

    num_y = numel(y_unique);

    mi = 0;

    for i = 1:num_bins

        p_x = sum(x_bin == i)/n;

        if p_x == 0
            continue;
        end

        for j = 1:num_y

            y_val = y_unique(j);

            p_y = sum(y == y_val)/n;

            p_xy = sum( ...
                x_bin == i & y == y_val)/n;

            if p_xy > 0

                mi = mi + p_xy* ...
                    log2(p_xy/(p_x*p_y));

            end

        end

    end

    mi = max(mi, 0);

end


%% ================================================================
% 10. Kendall Hierarchical Clustering
%% ================================================================

function Z = build_kendall_tree(X)

    d = size(X, 2);

    if d == 1

        Z = zeros(0, 3);
        return;

    end

    R = corr(X, ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');

    % Undefined correlations, e.g., constant features.

    R(~isfinite(R)) = 0;

    R = (R+R.')/2;

    R = max(-1, min(1, R));

    R(1:d+1:end) = 1;

    D = 1-abs(R);

    D(1:d+1:end) = 0;

    D = (D+D.')/2;

    Z = linkage(squareform(D), 'average');

end


%% ================================================================
% 11. Generate Coarse Candidate Cluster Counts
%% ================================================================

function candidates = get_coarse_candidates( ...
    Z, d, c_max, M)

    if d == 1 || c_max == 1

        candidates = 1;
        return;

    end

    D_max = Z(end, 3);

    thresholds = linspace(0, D_max, M);

    thresholds = max(thresholds, 1e-5);

    candidates = zeros(numel(thresholds), 1);

    for i = 1:numel(thresholds)

        candidates(i) = ...
            d-sum(Z(:, 3) <= thresholds(i));

    end

    candidates = candidates( ...
        candidates >= 1 & candidates <= c_max);

    candidates = unique([1; candidates(:); c_max]);

end


%% ================================================================
% 12. Exact Tree Cut
%
% Retain exactly c clusters by applying the first d-c merges.
% This avoids incorrect cluster counts caused by tied heights.
%% ================================================================

function cluster_id = cut_tree_exact(Z, d, c)

    assert(c >= 1 && c <= d, ...
        'Invalid target cluster count.');

    if c == 1

        cluster_id = ones(d, 1);
        return;

    elseif c == d

        cluster_id = (1:d).';
        return;

    end

    parent = 1:d;

    representative = zeros(2*d-1, 1);

    representative(1:d) = (1:d).';

    %% Apply the first d-c hierarchical merges

    for t = 1:d-c

        a = Z(t, 1);
        b = Z(t, 2);

        ra = representative(a);
        rb = representative(b);

        while parent(ra) ~= ra
            ra = parent(ra);
        end

        while parent(rb) ~= rb
            rb = parent(rb);
        end

        parent(rb) = ra;

        representative(d+t) = ra;

    end

    %% Determine final cluster roots

    roots = zeros(d, 1);

    for i = 1:d

        r = i;

        while parent(r) ~= r
            r = parent(r);
        end

        roots(i) = r;

    end

    [~, ~, cluster_id] = unique(roots, 'stable');

    cluster_id = cluster_id(:);

    assert(numel(unique(cluster_id)) == c, ...
        'Exact tree cut failed.');

end


%% ================================================================
% 13. Build Cluster Compression Model
%% ================================================================

function model = build_cluster_model( ...
    cluster_id, base_w, K)

    cluster_id = cluster_id(:);
    base_w = base_w(:);

    c = numel(unique(cluster_id));

    members = cell(c, 1);
    cluster_w = cell(c, 1);

    for q = 1:c

        idx = find(cluster_id == q);

        assert(~isempty(idx), ...
            'Empty cluster detected.');

        w = base_w(idx);

        s = sum(w);

        if ~isfinite(s) || s <= 1e-12

            w = ones(numel(idx), 1)/numel(idx);

        else

            w = w/s;

        end

        members{q} = idx;
        cluster_w{q} = w;

    end

    model = struct();

    model.c = c;
    model.K = K;

    model.cluster_id = cluster_id;

    model.members = members;
    model.cluster_w = cluster_w;

    model.base_w = base_w;

end


%% ================================================================
% 14. Evaluate Candidate Cluster Count
%
% Each candidate is evaluated on all independent inner folds.
% Mean validation accuracy is used for model selection.
%% ================================================================

function score = evaluate_candidate( ...
    c, inner_models, d, K)

    L = numel(inner_models);

    fold_acc = zeros(L, 1);

    for l = 1:L

        current = inner_models{l};

        cluster_id = cut_tree_exact( ...
            current.Z, d, c);

        model = build_cluster_model( ...
            cluster_id, current.base_w, K);

        n_eval = numel(current.y_eval);

        predictions = zeros(n_eval, 1);

        for j = 1:n_eval

            CBPA = current.CBPA{j};

            B_cluster = compress_by_model( ...
                CBPA, model);

            predictions(j) = ...
                fuse_and_predict(B_cluster, K);

        end

        fold_acc(l) = mean( ...
            predictions == current.y_eval);

    end

    score = mean(fold_acc);

end


%% ================================================================
% 15. Select Best Candidate
%
% Tie-breaking rule:
%   Prefer the smaller number of clusters.
%% ================================================================

function [best_c, best_acc] = ...
    select_best_candidate(candidates, scores)

    assert(~isempty(candidates), ...
        'No candidate cluster configurations.');

    assert(all(isfinite(scores)), ...
        'Invalid candidate evaluation scores.');

    best_acc = max(scores);

    tied = abs(scores-best_acc) <= 1e-12;

    best_c = min(candidates(tied));

    best_acc = scores( ...
        find(candidates == best_c, 1));

end


%% ================================================================
% 16. Stratified Validation Subsampling
%% ================================================================

function idx = stratified_subsample(y, max_samples)

    y = y(:);

    N = numel(y);

    if N <= max_samples

        idx = (1:N).';
        return;

    end

    classes = unique(y);

    K = numel(classes);

    counts = zeros(K, 1);

    for k = 1:K
        counts(k) = sum(y == classes(k));
    end

    target = max_samples*counts/N;

    allocation = floor(target);

    if max_samples >= K
        allocation = max(allocation, 1);
    end

    allocation = min(allocation, counts);

    %% Adjust allocation to match the exact sample budget

    while sum(allocation) < max_samples

        deficit = target-allocation;

        deficit(allocation >= counts) = -inf;

        [~, k] = max(deficit);

        allocation(k) = allocation(k)+1;

    end

    min_allocation = zeros(K, 1);

    if max_samples >= K
        min_allocation(:) = 1;
    end

    while sum(allocation) > max_samples

        excess = allocation-target;

        excess(allocation <= min_allocation) = -inf;

        [~, k] = max(excess);

        allocation(k) = allocation(k)-1;

    end

    %% Sample independently within each class

    idx = [];

    for k = 1:K

        class_idx = find(y == classes(k));

        nk = allocation(k);

        if nk > 0

            selected = class_idx( ...
                randperm(numel(class_idx), nk));

            idx = [idx; selected(:)];

        end

    end

    idx = sort(idx);

    assert(numel(idx) == max_samples, ...
        'Incorrect validation subsample size.');

end


%% ================================================================
% 17. Generate Feature-Level BPAs
%% ================================================================

function CBPA_all = generate_bpas( ...
    X, means, stds, K)

    [N, d] = size(X);

    nF = 2^K-1;

    CBPA_all = cell(N, 1);

    assert(exist('Gaussian_BPA', 'file') ~= 0, ...
        'Missing dependency: Gaussian_BPA.m');

    for i = 1:N

        CBPA = zeros(d, nF);

        for f = 1:d

            scores = zeros(1, K);

            for k = 1:K

                scores(k) = normpdf( ...
                    X(i, f), ...
                    means(k, f), ...
                    stds(k, f));

            end

            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12

                probs = ones(1, K)/K;

            else

                probs = scores/s;

            end

            m = Gaussian_BPA(K, probs);

            CBPA(f, :) = normalize_bba(m);

        end

        CBPA_all{i} = CBPA;

    end

end


%% ================================================================
% 18. Weighted Evidence Compression
%% ================================================================

function B_cluster = compress_by_model(CBPA, model)

    c = model.c;

    [d, nF] = size(CBPA);

    assert(d == numel(model.cluster_id), ...
        'Feature dimension mismatch.');

    B_cluster = zeros(c, nF);

    for q = 1:c

        idx = model.members{q};

        w = model.cluster_w{q};

        m = w(:).'*CBPA(idx, :);

        B_cluster(q, :) = normalize_bba(m);

    end

end


%% ================================================================
% 19. Dempster Fusion and Pignistic Classification
%% ================================================================

function [pred, betP] = fuse_and_predict(M, K)

    m = M(1, :);

    for q = 2:size(M, 1)

        m = DS_matrix_combination( ...
            K, m, M(q, :));

    end

    m = normalize_bba(m);

    betP = bpa_to_ppt(m, K);

    [~, pred] = max(betP);

end


%% ================================================================
% 20. Pignistic Probability Transformation
%% ================================================================

function betP = bpa_to_ppt(m, K)

    persistent cached_K cached_PPT

    if isempty(cached_K)

        cached_K = [];
        cached_PPT = {};

    end

    pos = find(cached_K == K, 1);

    if isempty(pos)

        PPT = zeros(2^K-1, K);

        idx = 1;

        for card = 1:K

            subsets = nchoosek(1:K, card);

            for i = 1:size(subsets, 1)

                PPT(idx, subsets(i, :)) = 1/card;

                idx = idx+1;

            end

        end

        cached_K(end+1) = K;

        cached_PPT{end+1} = PPT;

        pos = numel(cached_K);

    end

    betP = m*cached_PPT{pos};

end


%% ================================================================
% 21. BPA Normalization
%% ================================================================

function m = normalize_bba(m)

    m = max(m(:).', 0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end