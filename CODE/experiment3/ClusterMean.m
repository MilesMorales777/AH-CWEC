function varargout = ClusterMean(action, varargin)
% ================================================================
% ClusterMean
%
% Cluster-NoWeighted ablation of AH-CWEC.
%
% Description:
%   Group feature-induced evidence sources using Kendall-based
%   clustering and perform unweighted intra-cluster compression.
%
% Usage:
%
%   model = ClusterMean( ...
%       'train', X_train, y_train, means, stds, K, mode);
%
%   model = ClusterMean( ...
%       'train', X_train, y_train, means, stds, ...
%       K, mode, c_max, sim_mode);
%
%   B_cluster = ClusterMean('compress', CBPA, model);
%
% Additional interface:
%
%   model = ClusterMean('from_model', model_AHCWEC);
%
%   This interface directly reuses the clustering structure
%   of a trained AH-CWEC model while replacing its weighted
%   compression with uniform averaging.
%
% Notes:
%
%   1. The cluster number is manually specified.
%
%   2. No adaptive cluster-number search is performed.
%
%   3. All model parameters are estimated exclusively from
%      the supplied training data.
%
%   4. Independent inner validation is unnecessary when the
%      cluster number is specified independently in advance.
%
%   5. Average linkage is used in the exact clustering mode.
%
%   6. Exact-count dendrogram cutting guarantees the
%      requested number of nonempty clusters.
%
%   7. The original reliability statistics are retained
%      for compatibility and recording only.
%
% ================================================================

    switch lower(action)

        case 'train'

            model = train_model(varargin{:});

            varargout{1} = model;

        case 'compress'

            B_cluster = compress_by_model(varargin{:});

            varargout{1} = B_cluster;

        case 'from_model'

            model = create_from_ahcwec_model(varargin{:});

            varargout{1} = model;

        otherwise

            error(['Unknown action. Use ''train'', ' ...
                   '''compress'', or ''from_model''.']);

    end

end


%% ================================================================
% 1. Train Fixed-Cluster-Number Model
%% ================================================================

function model = train_model( ...
    X_train, y_train, means, stds, ...
    K, mode, c_max, sim_mode)

    %% ------------------------------------------------------------
    % 1.1 Default arguments
    %% ------------------------------------------------------------

    if nargin < 6 || isempty(mode)

        mode = 'default';

    end

    if nargin < 8 || isempty(sim_mode)

        % Retain the original default mode.
        % Use 'exact' explicitly in formal comparative experiments.

        sim_mode = 'fast';

    end

    X_train = double(X_train);

    y_train = y_train(:);

    [n_train, num_features] = size(X_train);


    %% ------------------------------------------------------------
    % 1.2 Input validation
    %% ------------------------------------------------------------

    if n_train < 1 || num_features < 1

        error('Training data must not be empty.');

    end

    if n_train ~= numel(y_train)

        error('X_train and y_train have inconsistent sizes.');

    end

    if any(~isfinite(X_train(:)))

        error('X_train contains NaN or Inf values.');

    end

    if ~isscalar(K) || K < 2 || K ~= floor(K)

        error('K must be an integer greater than or equal to 2.');

    end

    if any(~ismember(y_train, 1:K))

        error('Training labels must be encoded as integers 1:K.');

    end

    for k = 1:K

        if ~any(y_train == k)

            error('Class %d is absent from training data.', k);

        end

    end


    %% ------------------------------------------------------------
    % 1.3 Specify the fixed cluster number
    %
    % No adaptive search is performed.
    %% ------------------------------------------------------------

    if nargin < 7 || isempty(c_max)

        c_max = num_features;

    end

    validateattributes( ...
        c_max, ...
        {'numeric'}, ...
        {'scalar', 'integer', 'positive', 'finite'});

    c = min(c_max, num_features);


    %% ------------------------------------------------------------
    % 1.4 Gaussian parameters
    %
    % Used only for reliability statistics.
    % Reliability weights do not participate in compression.
    %% ------------------------------------------------------------

    if isempty(means) || isempty(stds)

        [means, stds] = ...
            estimate_gaussian_params( ...
                X_train, y_train, K);

    else

        if ~isequal(size(means), [K, num_features]) || ...
           ~isequal(size(stds), [K, num_features])

            error('Invalid Gaussian parameter dimensions.');

        end

        means = double(means);

        stds = double(stds);

        if any(~isfinite(means(:)))

            error('Gaussian means contain NaN or Inf.');

        end

        invalid_sigma = ...
            ~isfinite(stds) | ...
            stds <= 1e-12;

        stds(invalid_sigma) = 1e-10;

    end


    %% ------------------------------------------------------------
    % 1.5 Feature reliability statistics
    %
    % Retained for compatibility and diagnostic recording.
    %
    % The resulting base_w is NOT used for compression.
    %% ------------------------------------------------------------

    [alpha_f, Q_f, base_w] = ...
        compute_feature_weights_fast( ...
            X_train, ...
            y_train, ...
            means, ...
            stds, ...
            K);


    %% ------------------------------------------------------------
    % 1.6 Fit the fixed-c clustering model
    %% ------------------------------------------------------------

    model = fit_cluster_model( ...
        X_train, ...
        y_train, ...
        alpha_f, ...
        Q_f, ...
        base_w, ...
        K, ...
        mode, ...
        c, ...
        sim_mode);


    %% ------------------------------------------------------------
    % 1.7 Additional model information
    %% ------------------------------------------------------------

    model.c_max = c_max;

    model.selected_c = c;

    model.num_features = num_features;

    model.outer_train_size = n_train;

    model.means = means;

    model.stds = stds;

    model.is_auto_search = false;

    model.selection_method = 'fixed-cluster-number';

    model.compression_type = 'uniform-average';

    model.inner_validation_used = false;


    %% ------------------------------------------------------------
    % 1.8 Final consistency checks
    %% ------------------------------------------------------------

    assert( ...
        model.c == c, ...
        'Actual cluster count differs from requested count.');

    assert( ...
        numel(model.cluster_id) == num_features, ...
        'Invalid cluster assignment dimension.');

    for q = 1:model.c

        assert( ...
            ~isempty(model.members{q}), ...
            'Unexpected empty cluster.');

    end

end


%% ================================================================
% 2. Fit Fixed-c Clustering Model
%% ================================================================

function model = fit_cluster_model( ...
    X_train, y_train, alpha_f, Q_f, ...
    base_w, K, mode, c, sim_mode)

    [~, num_features] = size(X_train);

    c = min(c, num_features);


    %% ------------------------------------------------------------
    % 2.1 Validate clustering mode
    %% ------------------------------------------------------------

    switch lower(sim_mode)

        case {'fast', 'approx', 'greedy'}

            algorithm = 'approximate-kendall';

            linkage_method = 'none';

        case {'exact', 'hierarchical', 'kendall'}

            algorithm = 'hierarchical-kendall';

            linkage_method = 'average';

        otherwise

            error('Unknown sim_mode. Use ''fast'' or ''exact''.');

    end


    %% ------------------------------------------------------------
    % 2.2 Boundary configurations
    %
    % c = 1:
    %   All features are compressed into one cluster.
    %
    % c = num_features:
    %   No evidence compression is performed.
    %% ------------------------------------------------------------

    Z = [];

    if c == 1

        cluster_id = ones(num_features, 1);

    elseif c == num_features

        cluster_id = (1:num_features).';

    else

        switch lower(sim_mode)

            case {'fast', 'approx', 'greedy'}

                cluster_id = ...
                    cluster_features_fast_kendall( ...
                        X_train, c);

            case {'exact', 'hierarchical', 'kendall'}

                [cluster_id, Z] = ...
                    cluster_features_exact_kendall( ...
                        X_train, c);

        end

    end


    %% ------------------------------------------------------------
    % 2.3 Relabel clusters
    %% ------------------------------------------------------------

    cluster_id = relabel_clusters(cluster_id);

    final_c = max(cluster_id);

    if final_c ~= c

        error(['Expected %d clusters, but obtained %d ' ...
               'nonempty clusters.'], ...
               c, final_c);

    end


    %% ------------------------------------------------------------
    % 2.4 Construct cluster membership
    %% ------------------------------------------------------------

    members = accumarray( ...
        cluster_id, ...
        (1:num_features).', ...
        [final_c, 1], ...
        @(v) {v}, ...
        {[]});


    %% ------------------------------------------------------------
    % 2.5 Construct uniform intra-cluster weights
    %
    % These weights are recorded explicitly.
    %
    % For feature v in cluster q:
    %
    %   w_vq = 1 / |C_q|
    %% ------------------------------------------------------------

    cluster_w = cell(final_c, 1);

    for q = 1:final_c

        idx = members{q};

        n_members = numel(idx);

        if n_members == 0

            error('Unexpected empty cluster.');

        end

        cluster_w{q} = ...
            ones(n_members, 1) / n_members;

    end


    %% ------------------------------------------------------------
    % 2.6 Construct final model
    %% ------------------------------------------------------------

    model = struct();

    model.c          = final_c;

    model.cluster_id = cluster_id;

    model.members    = members;

    model.cluster_w  = cluster_w;

    model.alpha_f    = alpha_f;

    model.Q_f        = Q_f;

    model.base_w     = base_w;

    model.K          = K;

    model.mode       = mode;

    model.sim_mode   = sim_mode;

    model.y_train    = y_train;

    model.algorithm  = algorithm;

    model.linkage_method = linkage_method;

    model.correlation_type = 'Kendall';

    model.linkage_tree = Z;

end


%% ================================================================
% 3. Create Unweighted Model from Existing AH-CWEC Model
%
% This function performs a strictly matched ablation:
%
%   Same training data
%   Same Gaussian parameters
%   Same cluster number
%   Same clustering partition
%   Same evidence generation
%   Different compression weights only
%
% The original AH-CWEC model is not modified.
%
% Note:
%   The supplied AH-CWEC model must have been trained without
%   accessing the outer test fold.
%% ================================================================

function model = create_from_ahcwec_model(model_AHCWEC)

    if ~isstruct(model_AHCWEC)

        error('The supplied AH-CWEC model must be a structure.');

    end

    required_fields = { ...
        'c', ...
        'cluster_id', ...
        'members', ...
        'K'};

    for i = 1:numel(required_fields)

        if ~isfield(model_AHCWEC, required_fields{i})

            error( ...
                'AH-CWEC model is missing field: %s', ...
                required_fields{i});

        end

    end


    %% Copy the original model

    model = model_AHCWEC;

    c = model.c;

    if ~isscalar(c) || c < 1 || c ~= floor(c)

        error('Invalid cluster count in the AH-CWEC model.');

    end

    if numel(model.members) ~= c

        error('Invalid cluster membership in AH-CWEC model.');

    end

    cluster_id = model.cluster_id(:);

    num_features = numel(cluster_id);

    if any(~ismember(cluster_id, 1:c)) || ...
       numel(unique(cluster_id)) ~= c

        error('Invalid cluster labels in AH-CWEC model.');

    end


    %% Replace reliability weights with uniform weights

    model.cluster_w = cell(c, 1);

    for q = 1:c

        idx = model.members{q}(:);

        expected_idx = find(cluster_id == q);

        if isempty(idx) || ...
           ~isequal(sort(idx), expected_idx)

            error('Inconsistent membership in cluster %d.', q);

        end

        model.members{q} = idx;

        model.cluster_w{q} = ...
            ones(numel(idx), 1) / numel(idx);

    end


    %% Record inherited clustering information

    model.num_features = num_features;

    model.selected_c = c;

    model.compression_type = 'uniform-average';

    model.selection_method = 'inherited-from-AHCWEC';

    model.is_auto_search = false;

    % This ablation does not conduct its own inner search.
    % Inherited validation metadata, if any, describes
    % the source AH-CWEC model.

    model.inner_validation_used = false;

    model.inherited_partition = true;

end


%% ================================================================
% 4. Intra-Cluster Unweighted Evidence Compression
%
% For cluster q:
%
%                 1
%   m_q(A) = ------------ * sum m_v(A)
%              |C_q|
%
% No reliability-based weighting is used.
%% ================================================================

function B_cluster = compress_by_model(CBPA, model)

    c = model.c;

    members = model.members;

    [num_features, nF] = size(CBPA);


    %% Validate input dimension

    if isfield(model, 'num_features')

        if num_features ~= model.num_features

            error(['The number of input BPAs differs ' ...
                   'from the trained feature dimension.']);

        end

    else

        if num_features ~= numel(model.cluster_id)

            error('Invalid input BPA dimension.');

        end

    end

    if nF ~= 2^model.K - 1

        error('The number of BPA focal elements is invalid.');

    end

    if any(~isfinite(CBPA(:)))

        error('Input BPA matrix contains NaN or Inf values.');

    end


    %% Allocate compressed BPA matrix

    B_cluster = zeros(c, nF);


    %% Uniform intra-cluster averaging

    for q = 1:c

        idx = members{q};

        if isempty(idx)

            error('Unexpected empty cluster during compression.');

        end

        B_cluster(q, :) = ...
            mean(CBPA(idx, :), 1);

        B_cluster(q, :) = ...
            normalize_bba(B_cluster(q, :));

    end

end


%% ================================================================
% 5. Fast Approximate Kendall Clustering
%
% Farthest-first center selection followed by
% nearest-center assignment.
%
% This is an approximate partitioning procedure,
% NOT agglomerative hierarchical clustering.
%
% Each selected center is explicitly assigned to its
% own cluster to guarantee nonempty clusters.
%% ================================================================

function cluster_id = cluster_features_fast_kendall( ...
    X_train, c)

    [~, d] = size(X_train);

    c = min(c, d);


    %% Boundary configurations

    if c == 1

        cluster_id = ones(d, 1);

        return;

    end

    if c == d

        cluster_id = (1:d).';

        return;

    end


    %% ------------------------------------------------------------
    % 5.1 Select cluster centers
    %% ------------------------------------------------------------

    centers = zeros(c, 1);

    selected = false(d, 1);

    centers(1) = 1;

    selected(1) = true;


    %% Cache distances to selected centers

    D = zeros(d, c);

    D(:, 1) = kendall_distance_to_center( ...
        X_train, centers(1));

    D(centers(1), 1) = 0;

    bestDist = D(:, 1);

    bestDist(selected) = -inf;


    %% Farthest-first traversal

    for k = 2:c

        [~, center_idx] = max(bestDist);

        if selected(center_idx)

            error('Duplicate cluster center detected.');

        end

        centers(k) = center_idx;

        selected(center_idx) = true;

        D(:, k) = ...
            kendall_distance_to_center( ...
                X_train, center_idx);

        D(center_idx, k) = 0;

        bestDist = min(bestDist, D(:, k));

        bestDist(selected) = -inf;

    end


    %% ------------------------------------------------------------
    % 5.2 Assign each feature to its nearest center
    %% ------------------------------------------------------------

    [~, cluster_id] = min(D, [], 2);


    %% ------------------------------------------------------------
    % 5.3 Guarantee nonempty clusters
    %
    % When distances are tied, a selected center might otherwise
    % be assigned to another cluster.
    %% ------------------------------------------------------------

    for k = 1:c

        cluster_id(centers(k)) = k;

    end

    cluster_id = cluster_id(:);

    cluster_id = relabel_clusters(cluster_id);

    assert( ...
        max(cluster_id) == c, ...
        'Approximate clustering produced an invalid cluster count.');

end


%% ================================================================
% 6. Kendall Distance to a Selected Center
%% ================================================================

function distance = kendall_distance_to_center( ...
    X_train, center_idx)

    corr_to_center = corr( ...
        X_train, ...
        X_train(:, center_idx), ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');


    %% Handle undefined correlations

    corr_to_center(~isfinite(corr_to_center)) = 0;

    corr_to_center = ...
        max(-1, min(1, corr_to_center));


    %% Correlation-based dissimilarity

    distance = 1 - abs(corr_to_center);

    distance = distance(:);

    distance = max(0, min(1, distance));

    distance(center_idx) = 0;

end


%% ================================================================
% 7. Exact Kendall-Based Hierarchical Clustering
%
% Correlation:
%   Kendall rank correlation
%
% Dissimilarity:
%   Div(i,j) = 1 - abs(R(i,j))
%
% Linkage:
%   Average linkage
%
% Cutting:
%   Exact number of nonempty clusters
%
% No silent fallback to approximate clustering is allowed.
%% ================================================================

function [cluster_id, Z] = ...
    cluster_features_exact_kendall(X_train, c)

    [~, num_features] = size(X_train);


    %% Boundary configurations

    if num_features == 1 || c == 1

        cluster_id = ones(num_features, 1);

        Z = [];

        return;

    end

    if c == num_features

        cluster_id = (1:num_features).';

        Z = [];

        return;

    end


    %% ------------------------------------------------------------
    % 7.1 Check required functions
    %% ------------------------------------------------------------

    has_stats_toolbox = ...
        exist('linkage', 'file') == 2 && ...
        exist('squareform', 'file') == 2;

    if ~has_stats_toolbox

        error(['Exact hierarchical clustering requires ' ...
               'Statistics and Machine Learning Toolbox.']);

    end


    %% ------------------------------------------------------------
    % 7.2 Kendall correlation matrix
    %% ------------------------------------------------------------

    R = corr( ...
        X_train, ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');


    %% Handle constant features and numerical errors

    R(~isfinite(R)) = 0;

    R = max(-1, min(1, R));

    R = (R + R.') / 2;

    R(1:num_features+1:end) = 1;


    %% ------------------------------------------------------------
    % 7.3 Correlation-based dissimilarity matrix
    %% ------------------------------------------------------------

    Div = 1 - abs(R);

    Div = max(0, min(1, Div));

    Div = (Div + Div.') / 2;

    Div(1:num_features+1:end) = 0;


    %% ------------------------------------------------------------
    % 7.4 Average-linkage hierarchical clustering
    %
    % Consistent with the revised ClusterCompress.m
    % and the AH-CWEC manuscript.
    %% ------------------------------------------------------------

    D_vec = squareform(Div);

    Z = linkage(D_vec, 'average');


    %% ------------------------------------------------------------
    % 7.5 Exact-count dendrogram cutting
    %% ------------------------------------------------------------

    cluster_id = cut_tree_exact( ...
        Z, num_features, c);

end


%% ================================================================
% 8. Exact-Count Dendrogram Cutting
%
% Execute exactly num_features-c_target merges.
%
% This avoids returning fewer clusters than requested
% when multiple linkage distances are tied.
%% ================================================================

function cluster_id = cut_tree_exact( ...
    Z, num_features, c_target)

    if c_target < 1 || ...
       c_target > num_features || ...
       c_target ~= floor(c_target)

        error('Requested cluster count is out of range.');

    end


    %% Boundary configurations

    if c_target == num_features

        cluster_id = (1:num_features).';

        return;

    end

    if c_target == 1

        cluster_id = ones(num_features, 1);

        return;

    end


    %% ------------------------------------------------------------
    % 8.1 Initialize disjoint-set representation
    %% ------------------------------------------------------------

    parent = (1:num_features).';

    tree_rep = zeros(2*num_features-1, 1);

    tree_rep(1:num_features) = ...
        (1:num_features).';


    %% ------------------------------------------------------------
    % 8.2 Execute the required number of merges
    %% ------------------------------------------------------------

    n_merges = num_features - c_target;

    for r = 1:n_merges

        left_node = Z(r, 1);

        right_node = Z(r, 2);

        root_left = find_root( ...
            parent, tree_rep(left_node));

        root_right = find_root( ...
            parent, tree_rep(right_node));

        if root_left ~= root_right

            root_new = min(root_left, root_right);

            root_old = max(root_left, root_right);

            parent(root_old) = root_new;

        else

            root_new = root_left;

        end

        tree_rep(num_features+r) = root_new;

    end


    %% ------------------------------------------------------------
    % 8.3 Extract final cluster assignments
    %% ------------------------------------------------------------

    root_ids = zeros(num_features, 1);

    for i = 1:num_features

        root_ids(i) = find_root(parent, i);

    end

    cluster_id = relabel_clusters(root_ids);

    assert( ...
        max(cluster_id) == c_target, ...
        'Exact-count dendrogram cutting failed.');

end


%% ================================================================
% 9. Find Disjoint-Set Root
%% ================================================================

function root = find_root(parent, node)

    root = node;

    while parent(root) ~= root

        root = parent(root);

    end

end


%% ================================================================
% 10. Relabel Clusters
%
% Convert arbitrary cluster labels to consecutive integers.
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
% 11. Gaussian Parameter Estimation
%
% Estimated exclusively from the supplied training data.
%% ================================================================

function [means, stds] = ...
    estimate_gaussian_params(X_train, y_train, K)

    y_train = y_train(:);

    num_features = size(X_train, 2);

    means = zeros(K, num_features);

    stds = zeros(K, num_features);

    for k = 1:K

        X_k = X_train(y_train == k, :);

        if isempty(X_k)

            error('Class %d is absent from training data.', k);

        end

        means(k, :) = mean(X_k, 1);

        stds(k, :) = std(X_k, 0, 1);

        invalid_sigma = ...
            ~isfinite(stds(k, :)) | ...
            stds(k, :) <= 1e-12;

        stds(k, invalid_sigma) = 1e-10;

    end

end


%% ================================================================
% 12. Original Feature Reliability Statistics
%
% Retained for model compatibility and diagnostic analysis.
%
% IMPORTANT:
%
%   These statistics do not affect cluster membership
%   or intra-cluster compression.
%
%   The original resubstitution accuracy is retained.
%   Major Concern 3 is not addressed in this revision.
%% ================================================================

function [alpha_f, Q_f, base_w] = ...
    compute_feature_weights_fast( ...
        X_train, y_train, means, stds, K)

    [n_train, num_features] = size(X_train);

    y_train = y_train(:);

    stds = max(stds, 1e-12);


    %% ------------------------------------------------------------
    % 12.1 Individual feature classification accuracy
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
    % 12.2 Fisher-inspired discriminability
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
    % 12.3 Normalize Fisher scores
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
    % 12.4 Reliability weights
    %
    % Recorded only; not used by ClusterMean.
    %% ------------------------------------------------------------

    base_w = ...
        (alpha_f + 1e-6) .* ...
        (Q_f + 1e-6);

end


%% ================================================================
% 13. Normalize BPA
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