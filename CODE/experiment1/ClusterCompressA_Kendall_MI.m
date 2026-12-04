function varargout = ClusterCompressA_Kendall_MI(action, varargin)
% ================================================================
% ClusterCompressA_Kendall_MI.m
%
% Final AH-CWEC: Non-adaptive Fixed-c Version
%
% Reliability      : OOF Balanced Accuracy
% Discriminability : Mutual Information
% Topology         : Absolute Kendall
% Linkage          : Average
% Cluster selection: Fixed cluster number
% Compression      : Weighted Soft Compression
%
% Usage:
%
%   model = ClusterCompressA_Kendall_MI( ...
%       'train', X_train, y_train, means, stds, K, ...
%       mode, c_max, sim_mode);
%
%   model = ClusterCompressA_Kendall_MI( ...
%       'train', X_train, y_train, means, stds, K, ...
%       mode, c_max, sim_mode, opts);
%
%   B_cluster = ClusterCompressA_Kendall_MI( ...
%       'compress', CBPA, model);
%
% Optional settings:
%
%   opts.reliability_folds = 3;
%   opts.reliability_seed  = 2026;
%
% Important:
%   c_max specifies the actual number of clusters.
%   c = min(c_max, num_features).
%
%   No adaptive search is performed.
%   No nested cluster-selection CV is performed.
%   OOF CV is used exclusively for reliability estimation.
%
% Compatible with the final W4 weighting mechanism.
% ================================================================

    switch lower(action)

        case 'train'

            varargout{1} = train_model(varargin{:});

        case 'compress'

            varargout{1} = compress_by_model(varargin{:});

        otherwise

            error('Unknown action. Use ''train'' or ''compress''.');

    end

end


%% ================================================================
% 1. Fixed-c Model Training
%% ================================================================

function model = train_model( ...
    X_train, y_train, means, stds, K, ...
    mode, c_max, sim_mode, opts)

    total_timer = tic;

    %% 1.1 Default parameters

    if nargin < 6 || isempty(mode)

        mode = 'default';

    end

    if nargin < 7 || isempty(c_max)

        error('The fixed cluster number c_max must be specified.');

    end

    if nargin < 8 || isempty(sim_mode)

        sim_mode = 'exact';

    end

    if nargin < 9 || isempty(opts)

        opts = struct();

    end

    opts = set_default_options(opts);

    %% 1.2 Input validation

    X_train = double(X_train);

    y_train = double(y_train(:));

    [N, d] = size(X_train);

    assert(N >= 1 && d >= 1, ...
        'Empty training data.');

    assert(numel(y_train) == N, ...
        'Feature and label dimensions differ.');

    assert(all(isfinite(X_train(:))), ...
        'Training data contains NaN or Inf.');

    assert(all(ismember(y_train, 1:K)), ...
        'Class labels must belong to 1:K.');

    class_counts = accumarray( ...
        y_train, 1, [K, 1]);

    assert(all(class_counts > 0), ...
        'A class is missing from the training data.');

    assert(strcmpi(sim_mode, 'exact'), ...
        'Only exact Kendall clustering is supported.');

    %% 1.3 Determine fixed number of clusters

    assert(isnumeric(c_max) && ...
           isscalar(c_max) && ...
           isfinite(c_max) && ...
           c_max >= 1 && ...
           c_max == floor(c_max), ...
        'c_max must be a positive integer.');

    c = min(c_max, d);

    %% 1.4 Gaussian parameter estimation
    %
    % Preserve externally supplied Gaussian parameters
    % for consistency with the adaptive AH-CWEC implementation.

    if isempty(means) || isempty(stds)

        [means, stds] = estimate_gaussian( ...
            X_train, y_train, K);

    end

    assert(isequal(size(means), [K, d]), ...
        'Invalid Gaussian mean dimensions.');

    assert(isequal(size(stds), [K, d]), ...
        'Invalid Gaussian standard deviation dimensions.');

    assert(all(isfinite(means(:))), ...
        'Invalid Gaussian means.');

    stds(~isfinite(stds) | ...
        stds <= 1e-12) = 1e-10;


    %% ============================================================
    % 2. Weighting Branch
    %
    % Reliability:
    %   OOF Balanced Accuracy
    %
    % Discriminability:
    %   Mutual Information
    %
    % Identical to the final W4 configuration.
    %% ============================================================

    [base_w, diagnostics] = ...
        compute_feature_weights( ...
            X_train, y_train, ...
            means, stds, K, opts);


    %% ============================================================
    % 3. Topology Branch
    %
    % Absolute Kendall similarity
    % Average-linkage hierarchical clustering
    %% ============================================================

    topology_timer = tic;

    Z = build_kendall_tree(X_train);

    topology_time = toc(topology_timer);


    %% ============================================================
    % 4. Fixed-c Hierarchical Tree Cutting
    %
    % No candidate search.
    % Exactly c clusters are generated.
    %% ============================================================

    cutting_timer = tic;

    cluster_id = cut_tree_exact(Z, d, c);

    model = build_cluster_model( ...
        cluster_id, base_w, K);

    cutting_time = toc(cutting_timer);


    %% ============================================================
    % 5. Store Model Information
    %% ============================================================

    %% Basic model information

    model.c = c;

    model.c_max = c_max;

    model.selected_c = c;

    model.mode = mode;

    model.sim_mode = sim_mode;

    model.K = K;

    model.num_features = d;

    model.outer_train_size = N;

    model.means = means;

    model.stds = stds;

    %% Fixed-c configuration

    model.is_auto_search = false;

    model.selection_mode = 'fixed';

    model.param_used = c_max;

    model.inner_val_accuracy = NaN;

    %% Weighting information

    model.weight_mode = 'W4';

    model.reliability_type = ...
        'OOF Balanced Accuracy';

    model.discriminability_type = ...
        'Mutual Information';

    model.alpha_f = diagnostics.alpha_f;

    model.Q_f = diagnostics.Q_f;

    model.Q_raw = diagnostics.Q_raw;

    model.base_w = base_w;

    model.weight_diagnostics = diagnostics;

    model.resub_accuracy = ...
        diagnostics.resub_accuracy;

    model.oof_accuracy = ...
        diagnostics.oof_accuracy;

    model.oof_balanced_accuracy = ...
        diagnostics.oof_balanced_accuracy;

    %% Topology information

    model.correlation_type = 'Kendall';

    model.topology_mode = 'Kendall';

    model.linkage_method = 'average';

    model.Z = Z;

    %% Reliability validation information

    model.reliability_seed = ...
        opts.reliability_seed;

    model.reliability_folds = ...
        diagnostics.actual_oof_folds;

    model.oof_assignment = ...
        diagnostics.oof_assignment;

    % No adaptive cluster selection is performed.

    model.validation = struct( ...
        'used', false, ...
        'method', 'fixed-c', ...
        'selected_c', c, ...
        'best_accuracy', NaN);

    model.validation_protocol = 'fixed-c';

    %% Runtime information

    model.weight_time = diagnostics.weight_time;

    model.topology_time = topology_time;

    model.cutting_time = cutting_time;

    model.selection_time = 0;

    model.total_internal_time = toc(total_timer);

    model.options = opts;

    %% Final consistency checks

    assert(numel(unique(model.cluster_id)) == c, ...
        'Actual cluster number differs from specified c.');

    assert(model.c == model.selected_c, ...
        'Fixed cluster number mismatch.');

    assert(max(abs( ...
        model.alpha_f(:)- ...
        model.oof_balanced_accuracy(:))) <= 1e-12, ...
        'Reliability must be OOF Balanced Accuracy.');

end


%% ================================================================
% 6. Default Options
%% ================================================================

function opts = set_default_options(opts)

    defaults = struct( ...
        'reliability_folds', 3, ...
        'reliability_seed', 2026);

    names = fieldnames(defaults);

    for i = 1:numel(names)

        name = names{i};

        if ~isfield(opts, name) || ...
                isempty(opts.(name))

            opts.(name) = defaults.(name);

        end

    end

    assert(isnumeric(opts.reliability_folds) && ...
           isscalar(opts.reliability_folds) && ...
           isfinite(opts.reliability_folds) && ...
           opts.reliability_folds >= 2 && ...
           opts.reliability_folds == ...
           floor(opts.reliability_folds), ...
        'Invalid reliability_folds.');

    assert(isnumeric(opts.reliability_seed) && ...
           isscalar(opts.reliability_seed) && ...
           isfinite(opts.reliability_seed) && ...
           opts.reliability_seed >= 0 && ...
           opts.reliability_seed <= 2^32-1 && ...
           opts.reliability_seed == ...
           floor(opts.reliability_seed), ...
        'Invalid reliability_seed.');

end


%% ================================================================
% 7. Final W4 Feature Weighting
%
% alpha_f:
%   OOF Balanced Accuracy
%
% Q_f:
%   Min-Max normalized Mutual Information
%
% Joint weight:
%   W_f = (alpha_f + epsilon1)*(Q_f + epsilon1)
%% ================================================================

function [base_w, info] = compute_feature_weights( ...
    X, y, means, stds, K, opts)

    weight_timer = tic;

    y = y(:);

    [~, d] = size(X);

    epsilon1 = 1e-6;

    %% 7.1 Resubstitution Accuracy
    %
    % Diagnostic only.
    % Not used for actual feature weighting.

    pred_resub = predict_individual_features( ...
        X, means, stds, K);

    alpha_resub = ...
        mean(pred_resub == y, 1).';

    %% 7.2 Independent OOF reliability estimation

    [alpha_oof, alpha_oof_ba, ...
        actual_oof_folds, oof_assignment] = ...
        compute_oof_accuracy( ...
            X, y, K, ...
            opts.reliability_folds, ...
            opts.reliability_seed);

    %% 7.3 OOF Balanced Accuracy

    alpha_f = alpha_oof_ba;

    %% 7.4 Mutual Information

    Q_raw = zeros(d, 1);

    for f = 1:d

        Q_raw(f) = calc_mutual_information( ...
            X(:, f), y);

    end

    assert(all(isfinite(Q_raw)), ...
        'Invalid mutual information values.');

    %% 7.5 Min-Max normalization

    Q_min = min(Q_raw);

    Q_max = max(Q_raw);

    if Q_max > Q_min

        Q_f = ...
            (Q_raw-Q_min)/(Q_max-Q_min);

    else

        % Neutral discriminability component when
        % all features have identical MI values.

        Q_f = ones(d, 1);

    end

    %% 7.6 Joint feature weights

    base_w = ...
        (alpha_f+epsilon1).* ...
        (Q_f+epsilon1);

    assert(all(isfinite(base_w)) && ...
           all(base_w >= 0), ...
        'Invalid joint feature weights.');

    %% 7.7 Weight distribution diagnostics

    w = base_w/sum(base_w);

    sorted_w = sort(w, 'descend');

    info = struct();

    info.weight_mode = 'W4';

    info.alpha_f = alpha_f;

    info.Q_f = Q_f;

    info.Q_raw = Q_raw;

    info.base_w = base_w;

    info.normalized_weights = w;

    %% Reliability diagnostics

    info.resub_accuracy = alpha_resub;

    info.oof_accuracy = alpha_oof;

    info.oof_balanced_accuracy = alpha_oof_ba;

    info.resub_oof_gap = ...
        alpha_resub-alpha_oof;

    info.actual_oof_folds = actual_oof_folds;

    info.oof_assignment = oof_assignment;

    info.reliability_seed = ...
        opts.reliability_seed;

    %% Weight entropy

    if d > 1

        info.weight_entropy = ...
            -sum(w.*log(max(w, realmin)))/log(d);

    else

        info.weight_entropy = 0;

    end

    %% Effective number of weighted features

    info.effective_features = ...
        1/sum(w.^2);

    %% Weight concentration

    info.top1_weight = sorted_w(1);

    info.top3_weight = ...
        sum(sorted_w(1:min(3, d)));

    info.top5_weight = ...
        sum(sorted_w(1:min(5, d)));

    %% Runtime

    info.weight_time = toc(weight_timer);

end


%% ================================================================
% 8. Independent OOF Reliability Estimation
%
% Each training sample receives a prediction from a Gaussian
% classifier fitted without that sample.
%
% The reliability of each feature is calculated as the
% arithmetic mean of class-wise OOF recall.
%% ================================================================

function [alpha_acc, alpha_ba, L, assignment] = ...
    compute_oof_accuracy( ...
        X, y, K, requested_folds, seed)

    y = y(:);

    [N, d] = size(X);

    counts = accumarray(y, 1, [K, 1]);

    %% Determine feasible reliability fold count

    L = min(requested_folds, min(counts));

    assert(L >= 2, ...
        ['Insufficient class samples for independent ' ...
         'OOF reliability estimation.']);

    %% Preserve external random state

    original_rng = rng;

    rng_cleanup = onCleanup(@() rng(original_rng));

    rng(seed, 'twister');

    %% Stratified OOF cross-validation

    cv = cvpartition(y, 'KFold', L);

    pred_oof = zeros(N, d);

    assignment = zeros(N, 1);

    %% Independent fitting and prediction

    for l = 1:L

        tr = training(cv, l);

        va = test(cv, l);

        assert(~any(tr & va), ...
            'OOF fitting/validation overlap.');

        assert(all(tr | va), ...
            'Incomplete OOF partition.');

        assert(all(assignment(va) == 0), ...
            'Repeated OOF evaluation samples.');

        %% Refit Gaussian parameters independently

        [mu, sigma] = estimate_gaussian( ...
            X(tr, :), y(tr), K);

        %% Predict held-out samples

        pred_oof(va, :) = ...
            predict_individual_features( ...
                X(va, :), mu, sigma, K);

        assignment(va) = l;

    end

    %% OOF completeness audit

    assert(all(assignment >= 1 & ...
               assignment <= L), ...
        'Incomplete OOF assignments.');

    assert(all(pred_oof(:) >= 1 & ...
               pred_oof(:) <= K), ...
        'Invalid OOF predictions.');

    %% Ordinary OOF Accuracy

    correct = pred_oof == y;

    alpha_acc = mean(correct, 1).';

    %% Class-wise OOF recall

    class_recall = zeros(K, d);

    for k = 1:K

        idx = y == k;

        assert(any(idx), ...
            'Missing class in OOF evaluation.');

        class_recall(k, :) = ...
            mean(correct(idx, :), 1);

    end

    %% OOF Balanced Accuracy

    alpha_ba = mean(class_recall, 1).';

    assert(all(isfinite(alpha_ba)) && ...
           all(alpha_ba >= 0) && ...
           all(alpha_ba <= 1), ...
        'Invalid OOF Balanced Accuracy.');

end


%% ================================================================
% 9. Gaussian Parameter Estimation
%% ================================================================

function [means, stds] = estimate_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);

    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        assert(~isempty(Xk), ...
            'Class %d is absent from fitting data.', k);

        means(k, :) = mean(Xk, 1);

        stds(k, :) = std(Xk, 0, 1);

    end

    %% Numerical safeguards

    stds(~isfinite(stds) | ...
        stds <= 1e-12) = 1e-10;

end


%% ================================================================
% 10. Individual Gaussian Feature Classification
%
% Log-density computation avoids numerical underflow.
% Equal class priors are used.
%
% Strict comparison preserves first-class tie-breaking.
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
% 11. Mutual Information
%
% Identical estimation procedure to the final W4 version:
%
%   Equal-width discretization
%   Number of bins = 10
%   Logarithm base = 2
%% ================================================================

function mi = calc_mutual_information(x, y)

    x = x(:);

    y = y(:);

    num_bins = 10;

    n = numel(x);

    assert(n == numel(y), ...
        'MI feature/label dimension mismatch.');

    %% Constant feature

    if max(x) == min(x)

        mi = 0;

        return;

    end

    %% Equal-width discretization

    edges = linspace( ...
        min(x)-eps, ...
        max(x)+eps, ...
        num_bins+1);

    [~, x_bin] = histc(x, edges);

    %% Include the final right boundary

    x_bin(x_bin == num_bins+1) = num_bins;

    assert(all(x_bin >= 1 & ...
               x_bin <= num_bins), ...
        'Invalid MI bin assignment.');

    %% Class labels

    y_unique = unique(y);

    num_y = numel(y_unique);

    mi = 0;

    %% Empirical mutual information

    for i = 1:num_bins

        p_x = sum(x_bin == i)/n;

        if p_x == 0

            continue;

        end

        for j = 1:num_y

            y_val = y_unique(j);

            p_y = sum(y == y_val)/n;

            p_xy = sum( ...
                x_bin == i & ...
                y == y_val)/n;

            if p_xy > 0

                mi = mi+ ...
                    p_xy*log2( ...
                        p_xy/(p_x*p_y));

            end

        end

    end

    %% Numerical safeguard

    mi = max(mi, 0);

end


%% ================================================================
% 12. Kendall Hierarchical Tree
%
% Similarity:
%   R(i,j) = abs(Kendall correlation)
%
% Distance:
%   D(i,j) = 1 - abs(R(i,j))
%
% Linkage:
%   Average
%% ================================================================

function Z = build_kendall_tree(X)

    d = size(X, 2);

    if d == 1

        Z = zeros(0, 3);

        return;

    end

    %% Kendall correlation matrix

    R = corr(X, ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');

    %% Handle constant features and numerical errors

    R(~isfinite(R)) = 0;

    R = (R+R.')/2;

    R = max(-1, min(1, R));

    R(1:d+1:end) = 1;

    %% Correlation-based distance

    D = 1-abs(R);

    D = (D+D.')/2;

    D(1:d+1:end) = 0;

    %% Average-linkage hierarchical clustering

    Z = linkage( ...
        squareform(D), ...
        'average');

end


%% ================================================================
% 13. Exact Fixed-c Hierarchical Tree Cutting
%
% Unlike cluster(Z,'maxclust',c), the following procedure
% guarantees exactly c nonempty clusters, including cases
% involving tied hierarchical merge heights.
%% ================================================================

function cluster_id = cut_tree_exact(Z, d, c)

    assert(c >= 1 && ...
           c <= d && ...
           c == floor(c), ...
        'Invalid fixed cluster count.');

    %% Special case: all features in one cluster

    if c == 1

        cluster_id = ones(d, 1);

        return;

    end

    %% Special case: no compression

    if c == d

        cluster_id = (1:d).';

        return;

    end

    %% Initialize union-find structure

    parent = 1:d;

    representative = zeros(2*d-1, 1);

    representative(1:d) = (1:d).';

    %% Execute exactly d-c hierarchical merges

    for t = 1:d-c

        a = Z(t, 1);

        b = Z(t, 2);

        ra = representative(a);

        rb = representative(b);

        %% Find roots

        while parent(ra) ~= ra

            ra = parent(ra);

        end

        while parent(rb) ~= rb

            rb = parent(rb);

        end

        %% Merge clusters

        parent(rb) = ra;

        representative(d+t) = ra;

    end

    %% Obtain final feature roots

    roots = zeros(d, 1);

    for i = 1:d

        r = i;

        while parent(r) ~= r

            r = parent(r);

        end

        roots(i) = r;

    end

    %% Assign consecutive cluster identifiers

    [~, ~, cluster_id] = ...
        unique(roots, 'stable');

    cluster_id = cluster_id(:);

    %% Verify exact cluster count

    assert(numel(unique(cluster_id)) == c, ...
        'Exact hierarchical tree cutting failed.');

end


%% ================================================================
% 14. Build Cluster Compression Model
%
% Cluster-wise normalization:
%
%                  W_v
%   w_v = --------------------
%          sum_{j in C_q} W_j
%% ================================================================

function model = build_cluster_model( ...
    cluster_id, base_w, K)

    cluster_id = cluster_id(:);

    base_w = base_w(:);

    assert(numel(cluster_id) == numel(base_w), ...
        'Feature and weight dimensions differ.');

    c = numel(unique(cluster_id));

    members = cell(c, 1);

    cluster_w = cell(c, 1);

    %% Compute normalized cluster weights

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

        assert(all(isfinite(w)) && ...
               all(w >= 0), ...
            'Invalid cluster weights.');

        assert(abs(sum(w)-1) <= 1e-10, ...
            'Cluster weights are not normalized.');

        members{q} = idx;

        cluster_w{q} = w;

    end

    %% Store compression model

    model = struct();

    model.c = c;

    model.K = K;

    model.cluster_id = cluster_id;

    model.members = members;

    model.cluster_w = cluster_w;

    model.base_w = base_w;

end


%% ================================================================
% 15. Weighted Soft Evidence Compression
%
% For each cluster C_q:
%
%   m_q(A) = sum_{v in C_q} w_v*m_v(A)
%
% The resulting BPA is a convex combination of the original
% feature-level BPAs.
%% ================================================================

function B_cluster = compress_by_model(CBPA, model)

    c = model.c;

    [d, nF] = size(CBPA);

    assert(d == numel(model.cluster_id), ...
        'Feature dimension mismatch.');

    assert(nF == 2^model.K-1, ...
        'BPA dimension mismatch.');

    B_cluster = zeros(c, nF);

    %% Compress each cluster independently

    for q = 1:c

        idx = model.members{q};

        w = model.cluster_w{q};

        %% Weighted soft compression

        M_subset = CBPA(idx, :);

        m = w(:).'*M_subset;

        B_cluster(q, :) = normalize_bba(m);

    end

end


%% ================================================================
% 16. BPA Normalization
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