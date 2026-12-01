function varargout = ClusterCompress_Nested(action, varargin)
% AH-CWEC with nested cross-validation.
%
% Each inner fold independently estimates:
%   Gaussian parameters, feature weights and clustering tree.
%
% The selected cluster number is used to refit the final model
% on the complete outer training fold.

    switch lower(action)
        case 'train'
            varargout{1} = train_model(varargin{:});
        case 'compress'
            varargout{1} = compress_by_model(varargin{:});
        otherwise
            error('Unknown action.');
    end
end


%% ================================================================
% 1. Model Training
%% ================================================================

function model = train_model(X_train, y_train, means, stds, ...
                             K, mode, param_in, sim_mode, opts)

    if nargin < 6 || isempty(mode), mode = 'default'; end
    if nargin < 7 || isempty(param_in), param_in = 'auto'; end
    if nargin < 8 || isempty(sim_mode), sim_mode = 'exact'; end
    if nargin < 9 || isempty(opts), opts = struct(); end

    defaults = struct( ...
        'inner_folds', 3, ...
        'max_eval_samples', 250, ...
        'num_coarse_steps', 12, ...
        'fine_radius', 2, ...
        'inner_seed', []);

    fields = fieldnames(defaults);

    for i = 1:numel(fields)
        f = fields{i};
        if ~isfield(opts, f) || isempty(opts.(f))
            opts.(f) = defaults.(f);
        end
    end

    y_train = y_train(:);
    [N, d] = size(X_train);

    L = opts.inner_folds;

    % Preserve external random-number state.
    old_rng = rng;
    cleanup = onCleanup(@() rng(old_rng));

    if ~isempty(opts.inner_seed)
        rng(opts.inner_seed, 'twister');
    end

    %% 1.1 Determine cluster-search range

    if ischar(param_in) || isstring(param_in)

        if ~strcmpi(param_in, 'auto')
            error('Unknown cluster parameter.');
        end

        c_max = d;
        is_auto = true;

    elseif isnumeric(param_in) && isscalar(param_in)

        if param_in >= 1 && param_in == floor(param_in)
            c_max = min(param_in, d);
            is_auto = true;

        elseif param_in >= 0 && param_in < 1
            c_max = d;
            is_auto = false;

        else
            error('Invalid cluster parameter.');
        end

    else
        error('Invalid cluster parameter.');
    end

    %% 1.2 Initialize validation records

    validation = struct();

    validation.used = false;
    validation.method = 'nested-cross-validation';
    validation.inner_folds = L;
    validation.inner_seed = opts.inner_seed;

    validation.inner_train_indices = cell(L, 1);
    validation.inner_val_indices = cell(L, 1);
    validation.eval_indices = cell(L, 1);

    validation.inner_train_size = zeros(L, 1);
    validation.inner_val_size = zeros(L, 1);
    validation.eval_size = zeros(L, 1);

    validation.coarse_candidates = [];
    validation.coarse_scores = [];
    validation.fine_candidates = [];
    validation.fine_scores = [];

    validation.best_accuracy = NaN;
    validation.selected_c = NaN;
    validation.overlap_size = 0;
    validation.independent_validation = true;

    %% ============================================================
    % 2. Nested Cross-Validation
    %% ============================================================

    t_search = tic;

    if is_auto && c_max > 1

        % Ensure every class can participate in stratified CV.

        for k = 1:K

            if sum(y_train == k) < L
                error(['Class %d has fewer samples than ' ...
                       'the number of inner folds.'], k);
            end

        end

        inner_cv = cvpartition(y_train, 'KFold', L);

        inner_models = cell(L, 1);

        coarse = [];

        %% 2.1 Independently fit each inner fold

        for l = 1:L

            train_idx = find(training(inner_cv, l));
            val_idx = find(test(inner_cv, l));

            assert(isempty(intersect(train_idx, val_idx)), ...
                'Inner training/validation overlap.');

            X_inner = X_train(train_idx, :);
            y_inner = y_train(train_idx);

            %% Estimate Gaussian parameters independently.

            [mu_inner, sigma_inner] = ...
                estimate_gaussian(X_inner, y_inner, K);

            %% Estimate reliability weights independently.

            [~, ~, base_w_inner] = compute_feature_weights( ...
                X_inner, y_inner, mu_inner, sigma_inner, K);

            %% Build the inner-fold hierarchical tree.

            Z_inner = build_kendall_tree(X_inner);

            %% Select evaluation samples from validation only.

            if numel(val_idx) > opts.max_eval_samples

                local_idx = stratified_subsample( ...
                    y_train(val_idx), opts.max_eval_samples);

                eval_idx = val_idx(local_idx);

            else
                eval_idx = val_idx;
            end

            assert(isempty(intersect(train_idx, eval_idx)), ...
                'Evaluation samples overlap inner training.');

            %% Generate validation BPAs using inner parameters.

            CBPA_eval = generate_bpas( ...
                X_train(eval_idx, :), ...
                mu_inner, sigma_inner, K);

            %% Cache inner-fold components.

            inner_models{l} = struct( ...
                'Z', Z_inner, ...
                'base_w', base_w_inner, ...
                'CBPA', {CBPA_eval}, ...
                'y_eval', y_train(eval_idx));

            %% Collect coarse-search candidates.

            candidates = generate_coarse_candidates( ...
                Z_inner, d, c_max, opts.num_coarse_steps);

            coarse = union(coarse, candidates);

            %% Record inner-fold indices.

            validation.inner_train_indices{l} = train_idx;
            validation.inner_val_indices{l} = val_idx;
            validation.eval_indices{l} = eval_idx;

            validation.inner_train_size(l) = numel(train_idx);
            validation.inner_val_size(l) = numel(val_idx);
            validation.eval_size(l) = numel(eval_idx);

        end

        % All inner folds evaluate the same candidate counts.
        coarse = unique([1, coarse(:).', c_max]);

        %% 2.2 Coarse search

        best_acc = -inf;
        best_c = inf;

        coarse_scores = zeros(size(coarse));

        for i = 1:numel(coarse)

            c = coarse(i);

            acc = evaluate_nested_candidate( ...
                c, inner_models, d, K);

            coarse_scores(i) = acc;

            if better_candidate(acc, c, best_acc, best_c)
                best_acc = acc;
                best_c = c;
            end

        end

        %% 2.3 Fine search

        fine = max(1, best_c-opts.fine_radius): ...
               min(c_max, best_c+opts.fine_radius);

        fine = setdiff(fine, coarse, 'stable');

        fine_scores = zeros(size(fine));

        for i = 1:numel(fine)

            c = fine(i);

            acc = evaluate_nested_candidate( ...
                c, inner_models, d, K);

            fine_scores(i) = acc;

            if better_candidate(acc, c, best_acc, best_c)
                best_acc = acc;
                best_c = c;
            end

        end

        selected_c = best_c;

        %% Record nested-validation results.

        validation.used = true;
        validation.coarse_candidates = coarse;
        validation.coarse_scores = coarse_scores;
        validation.fine_candidates = fine;
        validation.fine_scores = fine_scores;
        validation.best_accuracy = best_acc;

    elseif is_auto

        selected_c = 1;

    end

    selection_time = toc(t_search);

    % Release inner-fold BPA caches before final refitting.
    clear inner_models CBPA_eval;


    %% ============================================================
    % 3. Refit on Complete Outer Training Data
    %% ============================================================

    t_refit = tic;

    %% 3.1 Final Gaussian parameters

    if isempty(means) || isempty(stds)

        [means, stds] = estimate_gaussian( ...
            X_train, y_train, K);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

    %% 3.2 Final reliability weights

    [alpha_f, Q_f, base_w] = compute_feature_weights( ...
        X_train, y_train, means, stds, K);

    %% 3.3 Final hierarchical clustering tree

    Z_final = build_kendall_tree(X_train);

    %% 3.4 Fix the selected cluster number

    if ~is_auto

        if d == 1
            selected_c = 1;
        else
            selected_c = d - sum(Z_final(:, 3) <= param_in);
        end

    end

    cluster_id = cut_tree_exact(Z_final, d, selected_c);

    model = build_cluster_model(cluster_id, base_w, K);

    refit_time = toc(t_refit);


    %% ============================================================
    % 4. Store Model Information
    %% ============================================================

    validation.selected_c = selected_c;
    validation.selection_time = selection_time;

    model.selected_c = selected_c;
    model.c_max = c_max;
    model.param_used = param_in;
    model.is_auto_search = is_auto;

    model.mode = mode;
    model.sim_mode = sim_mode;

    model.alpha_f = alpha_f;
    model.Q_f = Q_f;
    model.base_w = base_w;

    model.means = means;
    model.stds = stds;
    model.num_features = d;
    model.outer_train_size = N;

    model.linkage_method = 'average';
    model.correlation_type = 'Kendall';

    model.validation = validation;
    model.options = opts;

    model.inner_val_accuracy = validation.best_accuracy;

    model.inner_train_size = mean( ...
        validation.inner_train_size);

    model.inner_val_size = mean( ...
        validation.inner_val_size);

    model.validation_protocol = 'nested-cross-validation';

    model.selection_time = selection_time;
    model.refit_time = refit_time;

    model.total_internal_time = ...
        selection_time + refit_time;

    assert(model.c == selected_c, ...
        'Selected and actual cluster counts differ.');

end


%% ================================================================
% 5. Gaussian Parameter Estimation
%% ================================================================

function [means, stds] = estimate_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);
    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        if isempty(Xk)
            error('Class %d is absent from training data.', k);
        end

        means(k, :) = mean(Xk, 1);
        stds(k, :) = std(Xk, 0, 1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% ================================================================
% 6. Accuracy + Fisher Feature Weights
%% ================================================================

function [alpha_f, Q_f, base_w] = compute_feature_weights( ...
    X, y, means, stds, K)

    [N, d] = size(X);

    best_logp = -inf(N, d);
    preds = ones(N, d);

    % Resubstitution accuracy.

    for k = 1:K

        sigma = stds(k, :);

        logp = -0.5*((X-means(k, :))./sigma).^2 ...
               - log(sigma) - 0.5*log(2*pi);

        mask = logp > best_logp;

        best_logp(mask) = logp(mask);
        preds(mask) = k;

    end

    alpha_f = mean(preds == y(:), 1).';

    % Class-balanced Fisher-inspired score.

    mu_global = mean(means, 1);

    sb = sum((means-mu_global).^2, 1);
    sw = max(sum(stds.^2, 1), 1e-12);

    Q_f = (sb./sw).';
    Q_f(~isfinite(Q_f)) = 0;

    qmin = min(Q_f);
    qmax = max(Q_f);

    if qmax > qmin
        Q_f = (Q_f-qmin)/(qmax-qmin);
    else
        Q_f = ones(d, 1);
    end

    epsilon = 1e-6;

    base_w = (alpha_f+epsilon).*(Q_f+epsilon);

end


%% ================================================================
% 7. Kendall Hierarchical Clustering
%% ================================================================

function Z = build_kendall_tree(X)

    d = size(X, 2);

    if d == 1
        Z = [];
        return;
    end

    R = corr(X, 'Type', 'Kendall', 'Rows', 'pairwise');

    R(~isfinite(R)) = 0;
    R = max(-1, min(1, R));
    R = (R + R.')/2;
    R(1:d+1:end) = 1;

    Div = 1-abs(R);
    Div(1:d+1:end) = 0;

    Z = linkage(squareform(Div), 'average');

end


%% ================================================================
% 8. Coarse-Search Candidates
%% ================================================================

function candidates = generate_coarse_candidates( ...
    Z, d, c_max, num_steps)

    if d == 1 || c_max == 1
        candidates = 1;
        return;
    end

    if c_max == d
        D_min = 0;
    else
        D_min = Z(d-c_max, 3);
    end

    D_max = Z(end, 3);

    thresholds = linspace(D_min, D_max, num_steps);
    thresholds = max(thresholds, 1e-5);

    candidates = zeros(size(thresholds));

    for i = 1:numel(thresholds)

        candidates(i) = d-sum(Z(:, 3) <= thresholds(i));

    end

    candidates = candidates( ...
        candidates >= 1 & candidates <= c_max);

    candidates = unique([1, candidates, c_max]);

end


%% ================================================================
% 9. Nested Candidate Evaluation
%
% Every candidate cluster count is evaluated on all inner folds.
% The objective is the mean inner-fold classification accuracy.
%% ================================================================

function acc = evaluate_nested_candidate(c, inner_models, d, K)

    L = numel(inner_models);

    fold_acc = zeros(L, 1);

    for l = 1:L

        data = inner_models{l};

        cluster_id = cut_tree_exact(data.Z, d, c);

        model = build_cluster_model( ...
            cluster_id, data.base_w, K);

        N = numel(data.CBPA);
        preds = zeros(N, 1);

        for n = 1:N

            B = compress_by_model(data.CBPA{n}, model);

            preds(n) = fuse_and_predict(B, K);

        end

        fold_acc(l) = mean(preds == data.y_eval(:));

    end

    acc = mean(fold_acc);

end


function flag = better_candidate(acc, c, best_acc, best_c)

    tol = 1e-12;

    flag = acc > best_acc + tol || ...
        (abs(acc-best_acc) <= tol && c < best_c);

end


%% ================================================================
% 10. Stratified Evaluation Subsampling
%% ================================================================

function idx = stratified_subsample(y, max_samples)

    y = y(:);
    N = numel(y);
    target = min(N, max_samples);

    if target == N
        idx = (1:N).';
        return;
    end

    classes = unique(y);
    K = numel(classes);

    counts = zeros(K, 1);
    groups = cell(K, 1);

    for k = 1:K
        groups{k} = find(y == classes(k));
        counts(k) = numel(groups{k});
    end

    expected = target*counts/N;
    allocated = floor(expected);

    if target >= K
        minimum = ones(K, 1);
    else
        minimum = zeros(K, 1);
    end

    allocated = max(allocated, minimum);
    allocated = min(allocated, counts);

    while sum(allocated) > target

        valid = find(allocated > minimum);

        [~, p] = max(allocated(valid)-expected(valid));

        k = valid(p);
        allocated(k) = allocated(k)-1;

    end

    while sum(allocated) < target

        valid = find(allocated < counts);

        [~, p] = max(expected(valid)-allocated(valid));

        k = valid(p);
        allocated(k) = allocated(k)+1;

    end

    idx = [];

    for k = 1:K

        if allocated(k) > 0
            p = randperm(counts(k), allocated(k));
            idx = [idx; groups{k}(p(:))];
        end

    end

    idx = sort(idx);

end


%% ================================================================
% 11. BPA Generation
%% ================================================================

function CBPA_cache = generate_bpas(X, means, stds, K)

    [N, d] = size(X);

    nF = 2^K-1;

    CBPA_cache = cell(N, 1);

    for n = 1:N

        CBPA = zeros(d, nF);

        for v = 1:d

            scores = normpdf( ...
                X(n, v), means(:, v), stds(:, v));

            scores = scores(:).';
            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12
                probs = ones(1, K)/K;
            else
                probs = scores/s;
            end

            m = Gaussian_BPA(K, probs);

            CBPA(v, :) = normalize_bba(m);

        end

        CBPA_cache{n} = CBPA;

    end

end


%% ================================================================
% 12. Exact-Count Hierarchical Tree Cutting
%% ================================================================

function cluster_id = cut_tree_exact(Z, d, c)

    if c == 1
        cluster_id = ones(d, 1);
        return;
    end

    if c == d
        cluster_id = (1:d).';
        return;
    end

    parent = (1:d).';

    tree_rep = zeros(2*d-1, 1);
    tree_rep(1:d) = (1:d).';

    for r = 1:d-c

        a = find_root(parent, tree_rep(Z(r, 1)));
        b = find_root(parent, tree_rep(Z(r, 2)));

        root_new = min(a, b);
        root_old = max(a, b);

        parent(root_old) = root_new;
        tree_rep(d+r) = root_new;

    end

    roots = zeros(d, 1);

    for v = 1:d
        roots(v) = find_root(parent, v);
    end

    [~, ~, cluster_id] = unique(roots, 'stable');

end


function root = find_root(parent, node)

    root = node;

    while parent(root) ~= root
        root = parent(root);
    end

end


%% ================================================================
% 13. Construct Cluster Model
%% ================================================================

function model = build_cluster_model(cluster_id, base_w, K)

    cluster_id = cluster_id(:);

    c = numel(unique(cluster_id));

    members = cell(c, 1);
    cluster_w = cell(c, 1);

    for q = 1:c

        idx = find(cluster_id == q);

        w = base_w(idx);
        s = sum(w);

        if ~isfinite(s) || s <= 1e-12
            w = ones(numel(idx), 1)/numel(idx);
        else
            w = w/s;
        end

        members{q} = idx;
        cluster_w{q} = w(:);

    end

    model = struct();

    model.c = c;
    model.cluster_id = cluster_id;
    model.members = members;
    model.cluster_w = cluster_w;
    model.K = K;

end


%% ================================================================
% 14. Weighted Soft Evidence Compression
%% ================================================================

function B_cluster = compress_by_model(CBPA, model)

    nF = size(CBPA, 2);

    B_cluster = zeros(model.c, nF);

    for q = 1:model.c

        idx = model.members{q};
        w = model.cluster_w{q};

        B_cluster(q, :) = normalize_bba( ...
            w(:).'*CBPA(idx, :));

    end

end


%% ================================================================
% 15. Dempster Fusion and Decision
%% ================================================================

function pred = fuse_and_predict(B, K)

    m = B(1, :);

    for q = 2:size(B, 1)

        m = DS_matrix_combination(K, m, B(q, :));

    end

    m = normalize_bba(m);

    betP = bpa_to_ppt(m, K);

    [~, pred] = max(betP);

end


%% ================================================================
% 16. Pignistic Probability Transformation
%% ================================================================

function betP = bpa_to_ppt(m, K)

    persistent cached_K cached_PPT

    if isempty(cached_K)
        cached_K = [];
        cached_PPT = {};
    end

    pos = find(cached_K == K, 1);

    if isempty(pos)

        nF = 2^K-1;
        T = zeros(nF, K);

        r = 1;

        for card = 1:K

            subsets = nchoosek(1:K, card);

            for i = 1:size(subsets, 1)

                T(r, subsets(i, :)) = 1/card;
                r = r+1;

            end

        end

        cached_K(end+1) = K;
        cached_PPT{end+1} = T;

        pos = numel(cached_K);

    end

    betP = m(:).'*cached_PPT{pos};

end


%% ================================================================
% 17. BPA Normalization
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