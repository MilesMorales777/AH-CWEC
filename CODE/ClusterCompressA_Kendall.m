function varargout = ClusterCompressA_Kendall(action, varargin)
% ClusterCompressA_Kendall
%
% Usage:
%   model = ClusterCompressA_Kendall('train', X_train, y_train, means, stds, K, mode, c_max, sim_mode)
%   B_cluster = ClusterCompressA_Kendall('compress', CBPA, model)
%
% sim_mode:
%   'fast'  -> 真正降复杂度，通过迭代计算与中心的Kendall相关性来避免全矩阵计算
%   'exact' -> 保留完整 Kendall + clustering 思路
    switch lower(action)
        case 'train'
            model = train_model_optimized(varargin{:});
            varargout{1} = model;
        case 'compress'
            B_cluster = compress_by_model(varargin{:});
            varargout{1} = B_cluster;
        otherwise
            error('Unknown action. Use ''train'' or ''compress''.');
    end
end

%% ========================= 1. 训练阶段 =========================
function model = train_model_optimized(X_train, y_train, means, stds, K, mode, c_max, sim_mode)
    % 注意：现在 c_max 是第7个参数，sim_mode 是第8个参数
    if nargin < 8 || isempty(sim_mode)
        sim_mode = 'fast';   % 默认走低复杂度版本
    end
    [~, num_features] = size(X_train);
    d = num_features;
    
    %% Step 1: 确定聚类簇数 c (由外部输入的 c_max 决定)
    c = min(c_max, d);
    
    %% Step 2: 向量化计算特征权重
    [alpha_f, Q_f, base_w] = compute_feature_weights_fast(X_train, y_train, means, stds, K);
    
    %% Step 3: 聚类
    switch lower(sim_mode)
        case {'fast', 'approx', 'greedy'}
            % 真正降低复杂度：不构建完整 d x d Kendall 矩阵，只计算与中心的Kendall距离
            cluster_id = cluster_features_fast_kendall(X_train, c);
        case {'exact', 'hierarchical', 'kendall'}
            % 保留原思路：完整 Kendall
            R = corr(X_train, 'Type', 'Kendall', 'Rows', 'pairwise');
            Div = 1 - abs(R);
            Div(1:num_features+1:end) = 0;
            cluster_id = cluster_features_exact(Div, c);
        otherwise
            error('Unknown sim_mode. Use ''fast'' or ''exact''.');
    end
    
    %% Step 4: 成员分组
    members = accumarray(cluster_id, (1:num_features).', [c,1], @(v){v}, {[]});
    
    %% Step 5: 预计算每个 cluster 的归一化权重（compress 阶段直接用）
    cluster_w = cell(c,1);
    for r = 1:c
        idx = members{r};
        if isempty(idx)
            cluster_w{r} = [];
        else
            w = base_w(idx);
            s = sum(w);
            if s <= 1e-12
                w = ones(numel(idx),1) / numel(idx);
            else
                w = w / s;
            end
            cluster_w{r} = w;
        end
    end
    
    %% Step 6: 封装模型
    model = struct();
    model.c          = c;
    model.cluster_id = cluster_id;
    model.members    = members;
    model.cluster_w  = cluster_w;
    model.base_w     = base_w;
    model.mode       = mode;
    model.K          = K;
    model.alpha_f    = alpha_f;
    model.Q_f        = Q_f;
    model.sim_mode   = sim_mode;
end

%% ========================= 2. 压缩阶段 =========================
function B_cluster = compress_by_model(CBPA, model)
    c         = model.c;
    members   = model.members;
    cluster_w = model.cluster_w;
    [num_features, nF] = size(CBPA);
    B_cluster = zeros(c, nF);
    
    % 第一步：生成各个簇的加权平均证据
    for r = 1:c
        idx = members{r};
        if isempty(idx)
            B_cluster(r, end) = 1;
            continue;
        end
        w = cluster_w{r};              % 已在训练阶段归一化
        B_cluster(r, :) = w.' * CBPA(idx, :);
        B_cluster(r, :) = normalize_bba(B_cluster(r, :));
    end
end

%% ========================= 3. 向量化权重计算 =========================
function [alpha_f, Q_f, base_w] = compute_feature_weights_fast(X_train, y_train, means, stds, K)
    [n_train, num_features] = size(X_train);
    y_train = y_train(:);
    stds = max(stds, 1e-12);
    % 用 log-pdf 避免 normpdf 重复调用，按类别循环、按特征整体向量化
    best_logp = -inf(n_train, num_features);
    preds = ones(n_train, num_features, 'uint16');
    log_const = -0.5 * log(2*pi);
    for c = 1:K
        sigma = stds(c, :);
        Z = (X_train - means(c, :)) ./ sigma;
        logp = -0.5 .* (Z.^2) - log(sigma) + log_const;
        mask = logp > best_logp;
        best_logp(mask) = logp(mask);
        preds(mask) = uint16(c);
    end
    alpha_f = mean(preds == uint16(y_train), 1).';
    
    % Fisher score 向量化
    mu_global = mean(means, 1);
    sb = sum((means - mu_global).^2, 1);
    sw = max(sum(stds.^2, 1), 1e-12);
    Q_f = (sb ./ sw).';
    
    % 归一化 Q_f
    qmin = min(Q_f);
    qmax = max(Q_f);
    if qmax > qmin
        Q_f = (Q_f - qmin) / (qmax - qmin);
    else
        Q_f = ones(size(Q_f));
    end
    base_w = (alpha_f + 1e-6) .* (Q_f + 1e-6);
end

%% ========================= 4. 低复杂度 Kendall 聚类 =========================
function cluster_id = cluster_features_fast_kendall(X_train, c)
    [n, d] = size(X_train);
    c = min(c, d);
    
    % ---- Step 1: farthest-first 选中心（只计算与当前中心的距离）----
    centers = zeros(c, 1);
    centers(1) = 1; % 初始中心选第1个特征
    
    % 计算所有特征与第1个中心的Kendall系数
    corr_to_center = abs(corr(X_train, X_train(:, centers(1)), 'Type', 'Kendall', 'Rows', 'pairwise')); 
    % 处理 NaN 的情况
    corr_to_center(isnan(corr_to_center)) = 0;
    
    bestDist = 1 - corr_to_center;
    bestDist(centers(1)) = -inf;
    
    for k = 2:c
        [~, centers(k)] = max(bestDist);
        % 计算所有特征与新中心的Kendall系数
        corr_to_center = abs(corr(X_train, X_train(:, centers(k)), 'Type', 'Kendall', 'Rows', 'pairwise'));
        corr_to_center(isnan(corr_to_center)) = 0;
        
        bestDist = min(bestDist, 1 - corr_to_center);
        bestDist(centers(1:k)) = -inf;
    end
    
    % ---- Step 2: 所有特征分配到最近中心 ----
    D = zeros(d, c);
    for k = 1:c
        temp_corr = abs(corr(X_train, X_train(:, centers(k)), 'Type', 'Kendall', 'Rows', 'pairwise'));
        temp_corr(isnan(temp_corr)) = 0;
        D(:, k) = 1 - temp_corr;
    end
    [~, cluster_id] = min(D, [], 2);
end

%% ========================= 5. 原始精确聚类（保留） =========================
function cluster_id = cluster_features_exact(DistMat, c)
    has_stats_toolbox = exist('linkage','file') == 2 && ...
                        exist('squareform','file') == 2 && ...
                        exist('cluster','file') == 2;
    if has_stats_toolbox
        try
            D_vec = squareform(DistMat);
            Z = linkage(D_vec, 'average');
            cluster_id = cluster(Z, 'maxclust', c);
            return;
        catch
        end
    end
    % fallback：farthest-first（用完整 DistMat）
    n = size(DistMat, 1);
    centers = zeros(c, 1);
    centers(1) = 1;
    dist_to_centers = DistMat(:, centers(1));
    for k = 2:c
        [~, best_idx] = max(dist_to_centers);
        centers(k) = best_idx;
        dist_to_centers = min(dist_to_centers, DistMat(:, centers(k)));
    end
    cluster_id = zeros(n, 1);
    for i = 1:n
        [~, best_center] = min(DistMat(i, centers));
        cluster_id(i) = best_center;
    end
end

%% ========================= 6. 归一化 =========================
function m = normalize_bba(m)
    m = max(m, 0);
    s = sum(m);
    if ~isfinite(s) || s < 1e-12
        m = ones(size(m)) / numel(m);
    else
        m = m / s;
    end
end