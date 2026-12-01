function varargout = ClusterCompress_Original(action, varargin)
% AH-CWEC with original resubstitution-based validation.
%
% Candidate cluster numbers are evaluated on samples already
% used for parameter estimation and hierarchical clustering.
%
% This version serves as a reference for Experiment A.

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

    % Preserve external random-number state.
    old_rng = rng;
    cleanup = onCleanup(@() rng(old_rng));

    if ~isempty(opts.inner_seed)
        rng(opts.inner_seed, 'twister');
    end

    %% 1.1 Estimate Gaussian parameters

    t_fit = tic;

    if isempty(means) || isempty(stds)
        means = zeros(K, d);
        stds = zeros(K, d);

        for k = 1:K
            Xk = X_train(y_train == k, :);

            if isempty(Xk)
                error('Class %d is absent from training data.', k);
            end

            means(k, :) = mean(Xk, 1);
            stds(k, :) = std(Xk, 0, 1);
        end
    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

    %% 1.2 Feature reliability weights

    [alpha_f, Q_f, base_w] = compute_feature_weights( ...
        X_train, y_train, means, stds, K);

    %% 1.3 Kendall-based hierarchical clustering

    if d > 1
        R = corr(X_train, ...
            'Type', 'Kendall', 'Rows', 'pairwise');

        R(~isfinite(R)) = 0;
        R = max(-1, min(1, R));
        R = (R + R.') / 2;
        R(1:d+1:end) = 1;

        Div = 1 - abs(R);
        Div(1:d+1:end) = 0;

        Z = linkage(squareform(Div), 'average');
    else
        Div = 0;
        Z = [];
    end

    initial_fit_time = toc(t_fit);

    %% 1.4 Determine search range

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

    %% 1.5 Initialize evaluation records

    validation = struct( ...
        'used', false, ...
        'method', 'original-resubstitution', ...
        'inner_seed', opts.inner_seed, ...
        'inner_train_size', N, ...
        'inner_val_size', 0, ...
        'eval_size', 0, ...
        'inner_train_indices', (1:N).', ...
        'inner_val_indices', [], ...
        'eval_indices', [], ...
        'coarse_candidates', [], ...
        'coarse_scores', [], ...
        'fine_candidates', [], ...
        'fine_scores', [], ...
        'best_accuracy', NaN, ...
        'selected_c', NaN, ...
        'overlap_size', 0, ...
        'independent_validation', false);

    %% ============================================================
    % 2. Original Coarse-to-Fine Search
    %% ============================================================

    t_search = tic;

    if is_auto && c_max > 1

        % Original protocol:
        % Evaluation samples are reused from the fitted training set.

        if N <= opts.max_eval_samples
            eval_idx = (1:N).';
        else
            eval_idx = stratified_subsample( ...
                y_train, opts.max_eval_samples);
        end

        X_eval = X_train(eval_idx, :);
        y_eval = y_train(eval_idx);

        % Generate evaluation BPAs using full-training parameters.

        CBPA_eval = generate_bpas(X_eval, means, stds, K);

        %% 2.1 Coarse search

        if c_max == d
            D_min = 0;
        else
            D_min = Z(d-c_max, 3);
        end

        D_max = Z(end, 3);

        thresholds = linspace( ...
            D_min, D_max, opts.num_coarse_steps);

        thresholds = max(thresholds, 1e-5);

        coarse = zeros(size(thresholds));

        for i = 1:numel(thresholds)
            coarse(i) = d - sum(Z(:, 3) <= thresholds(i));
        end

        coarse = coarse(coarse >= 1 & coarse <= c_max);
        coarse = unique([1, coarse, c_max]);

        best_acc = -inf;
        best_c = inf;

        coarse_scores = zeros(size(coarse));

        for i = 1:numel(coarse)

            c = coarse(i);

            acc = evaluate_candidate( ...
                c, Z, d, base_w, CBPA_eval, y_eval, K);

            coarse_scores(i) = acc;

            if better_candidate(acc, c, best_acc, best_c)
                best_acc = acc;
                best_c = c;
            end
        end

        %% 2.2 Fine search

        fine = max(1, best_c-opts.fine_radius): ...
               min(c_max, best_c+opts.fine_radius);

        fine = setdiff(fine, coarse, 'stable');

        fine_scores = zeros(size(fine));

        for i = 1:numel(fine)

            c = fine(i);

            acc = evaluate_candidate( ...
                c, Z, d, base_w, CBPA_eval, y_eval, K);

            fine_scores(i) = acc;

            if better_candidate(acc, c, best_acc, best_c)
                best_acc = acc;
                best_c = c;
            end
        end

        selected_c = best_c;

        cluster_id = cut_tree_exact(Z, d, selected_c);

        %% 2.3 Record evaluation information

        validation.used = true;
        validation.inner_val_size = numel(eval_idx);
        validation.eval_size = numel(eval_idx);
        validation.inner_val_indices = eval_idx;
        validation.eval_indices = eval_idx;

        validation.coarse_candidates = coarse;
        validation.coarse_scores = coarse_scores;
        validation.fine_candidates = fine;
        validation.fine_scores = fine_scores;

        validation.best_accuracy = best_acc;
        validation.overlap_size = numel(eval_idx);

    elseif is_auto

        selected_c = 1;
        cluster_id = ones(d, 1);

    else

        % Fixed distance threshold.

        if d == 1
            cluster_id = 1;
        else
            selected_c = d - sum(Z(:, 3) <= param_in);
            cluster_id = cut_tree_exact(Z, d, selected_c);
        end

        selected_c = numel(unique(cluster_id));
    end

    selection_time = toc(t_search);

    %% ============================================================
    % 3. Construct Final Model
    %
    % No refitting is needed because all components were already
    % estimated using the complete outer training fold.
    %% ============================================================

    t_final = tic;

    model = build_cluster_model(cluster_id, base_w, K);

    finalization_time = toc(t_final);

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
    model.inner_train_size = N;
    model.inner_val_size = validation.inner_val_size;

    model.validation_protocol = 'original-resubstitution';

    model.initial_fit_time = initial_fit_time;
    model.selection_time = selection_time;
    model.finalization_time = finalization_time;
    model.refit_time = 0;

    model.total_internal_time = initial_fit_time + ...
        selection_time + finalization_time;

    assert(model.c == selected_c, ...
        'Selected and actual cluster counts differ.');

end


%% ================================================================
% 4. Accuracy + Fisher Feature Weights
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

    % Min-max normalization.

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
% 5. Stratified Evaluation Subsampling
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
% 6. BPA Generation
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
% 7. Candidate Evaluation
%% ================================================================

function acc = evaluate_candidate( ...
    c, Z, d, base_w, CBPA_eval, y_eval, K)

    cluster_id = cut_tree_exact(Z, d, c);

    model = build_cluster_model(cluster_id, base_w, K);

    N = numel(CBPA_eval);
    preds = zeros(N, 1);

    for n = 1:N

        B = compress_by_model(CBPA_eval{n}, model);

        preds(n) = fuse_and_predict(B, K);
    end

    acc = mean(preds == y_eval(:));

end


function flag = better_candidate(acc, c, best_acc, best_c)

    tol = 1e-12;

    flag = acc > best_acc + tol || ...
        (abs(acc-best_acc) <= tol && c < best_c);

end


%% ================================================================
% 8. Exact-Count Hierarchical Tree Cutting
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
% 9. Construct Cluster Model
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
% 10. Weighted Soft Evidence Compression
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
% 11. Dempster Fusion and Decision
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
% 12. Pignistic Probability Transformation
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
% 13. BPA Normalization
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