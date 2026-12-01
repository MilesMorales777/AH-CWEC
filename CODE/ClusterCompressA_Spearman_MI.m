function varargout = ClusterCompressA_Spearman_MI(action, varargin)
% ClusterCompressA_Spearman_MI  -- 结合 Spearman 聚类与 互信息(MI) 加权的特征压缩
%
% Usage:
%   model = ClusterCompressA_Spearman_MI('train', X_train, y_train, means, stds, K, mode, c_max, sim_mode)
%   B_cluster = ClusterCompressA_Spearman_MI('compress', CBPA, model)
%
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
    [n_train, num_features] = size(X_train);
    
    %% Step 1: 计算特征权重 (Weighting)
    alpha_f = zeros(num_features, 1);
    Q_f     = zeros(num_features, 1);
    
    for f = 1:num_features
        % --- 1.1 计算准确性 (Alpha) ---
        pdfs = zeros(n_train, K);
        for c = 1:K
            pdfs(:, c) = normpdf(X_train(:, f), means(c, f), stds(c, f));
        end
        [~, preds] = max(pdfs, [], 2);
        alpha_f(f) = mean(preds == y_train);
        
        % --- 1.2 计算确定性 (Q) - 【修改点1：使用互信息 MI】 ---
        Q_f(f) = calc_mutual_information(X_train(:, f), y_train);
    end
    
    % 归一化 Q_f (互信息非负，直接 Min-Max)
    if max(Q_f) > min(Q_f)
        Q_f = (Q_f - min(Q_f)) / (max(Q_f) - min(Q_f));
    else
        Q_f = ones(size(Q_f)); 
    end
    
    % --- 1.3 综合权重 ---
    base_w = (alpha_f + 1e-6) .* (Q_f + 1e-6);
    
    %% Step 2: 计算特征相似度 (Similarity) - 【修改点2：使用 Spearman】
    R = corr(X_train, 'Type', 'Spearman'); 
    Div = 1 - abs(R);  
    for i = 1:num_features
        Div(i,i) = 0;
    end
    
    %% Step 3: 执行聚类 (Clustering)
    c = min(c_max, num_features);
    cluster_id = cluster_features(Div, c);
    
    members = cell(c,1);
    for r = 1:c
        members{r} = find(cluster_id == r);
    end
    
    %% Step 4: 封装模型
    model = struct();
    model.c = c;
    model.cluster_id = cluster_id;
    model.members = members;
    model.base_w = base_w;
    model.mode = mode; 
    model.K = K;
end
%% ========================= 2. 压缩阶段 =========================
function B_cluster = compress_by_model(CBPA, model)
    c = model.c;
    members = model.members;
    base_w  = model.base_w;
    nF = size(CBPA, 2);
    
    B_cluster = zeros(c, nF);
    
    for r = 1:c
        idx = members{r}; 
        if isempty(idx)
            B_cluster(r, end) = 1; 
            continue; 
        end
        
        % 权重归一化与融合
        w = base_w(idx);
        if sum(w) <= 1e-12
            w = ones(size(w)) / length(w);
        else
            w = w / sum(w);
        end
        
        M_subset = CBPA(idx, :);
        B_cluster(r, :) = w.' * M_subset;
        B_cluster(r, :) = normalize_bba(B_cluster(r, :));
    end
end
%% ========================= 3. 辅助函数 =========================
function cluster_id = cluster_features(DistMat, c)
    n = size(DistMat, 1);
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
function m = normalize_bba(m)
    m = max(m, 0);
    s = sum(m);
    if ~isfinite(s) || s < 1e-12
        m = ones(size(m)) / numel(m);
    else
        m = m / s;
    end
end
% --- 互信息计算函数 (等宽分箱) ---
function mi = calc_mutual_information(x, y)
    num_bins = 10;
    n = length(x);
    
    if max(x) == min(x)
        mi = 0;
        return;
    end
    
    edges = linspace(min(x) - eps, max(x) + eps, num_bins + 1);
    [~, x_bin] = histc(x, edges); 
    
    y_unique = unique(y);
    num_y = length(y_unique);
    
    mi = 0;
    for i = 1:num_bins
        for j = 1:num_y
            y_val = y_unique(j);
            p_xy = sum(x_bin == i & y == y_val) / n;
            if p_xy > 0
                p_x = sum(x_bin == i) / n;
                p_y = sum(y == y_val) / n;
                mi = mi + p_xy * log2(p_xy / (p_x * p_y));
            end
        end
    end
end