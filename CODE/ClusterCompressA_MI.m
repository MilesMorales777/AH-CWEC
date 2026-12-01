function varargout = ClusterCompressA_MI(action, varargin)
% ClusterCompressA_MI  -- Scheme A (Optimized): Statistical Cluster & Compress
%
% Usage:
%   model = ClusterCompressA_MI('train', X_train, y_train, means, stds, K, mode, c_max, sim_mode)
%   B_cluster = ClusterCompressA_MI('compress', CBPA, model)
%
% Description:
%   This method groups features based on statistical correlation and compresses
%   them using a weighted average based on accuracy and Mutual Information (MI).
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
%% ========================= 1. 训练阶段 (优化版) =========================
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
        
        % --- 1.2 计算确定性 (Q) - 使用 互信息 (Mutual Information) ---
        % 调用自定义辅助函数计算特征与标签间的互信息
        Q_f(f) = calc_mutual_information(X_train(:, f), y_train);
    end
    
    % 归一化 Q_f (互信息非负，直接进行 Min-Max 归一化)
    if max(Q_f) > min(Q_f)
        Q_f = (Q_f - min(Q_f)) / (max(Q_f) - min(Q_f));
    else
        Q_f = ones(size(Q_f)); 
    end
    
    % --- 1.3 综合权重 ---
    base_w = (alpha_f + 1e-6) .* (Q_f + 1e-6);
    
    %% Step 2: 计算特征相似度 (Similarity)
    R = corr(X_train); % N x N 相关矩阵 (默认 Pearson)
    Div = 1 - abs(R);  % 距离矩阵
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
%% ========================= 2. 压缩阶段 (通用) =========================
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
    
    % Fallback: Farthest First Traversal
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
% --- 新增：互信息计算函数 ---
function mi = calc_mutual_information(x, y)
    % 采用等宽分箱法 (Binning) 将连续特征离散化为 10 个区间
    num_bins = 10;
    n = length(x);
    
    % 处理极端情况：特征值全相同
    if max(x) == min(x)
        mi = 0;
        return;
    end
    
    % 获取离散化索引
    edges = linspace(min(x) - eps, max(x) + eps, num_bins + 1);
    [~, x_bin] = histc(x, edges); 
    
    y_unique = unique(y);
    num_y = length(y_unique);
    
    mi = 0;
    % 遍历所有的 X 和 Y 组合，计算联合概率与边缘概率
    for i = 1:num_bins
        for j = 1:num_y
            y_val = y_unique(j);
            
            % 计算联合概率 P(x, y)
            p_xy = sum(x_bin == i & y == y_val) / n;
            
            if p_xy > 0
                % 计算边缘概率 P(x) 和 P(y)
                p_x = sum(x_bin == i) / n;
                p_y = sum(y == y_val) / n;
                
                % 累加香农互信息量
                mi = mi + p_xy * log2(p_xy / (p_x * p_y));
            end
        end
    end
end