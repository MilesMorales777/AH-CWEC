function varargout = ClusterCompressA(action, varargin)
% ClusterCompressA  -- Scheme A (Optimized): Statistical Cluster & Compress
%
% Usage:
%   model = ClusterCompressA('train', X_train, y_train, means, stds, K, mode, c_max, sim_mode)
%   B_cluster = ClusterCompressA('compress', CBPA, model)
%
% Description:
%   This method groups features based on statistical correlation and compresses
%   them using a weighted average based on accuracy and Fisher score.
%   Note: 'mode' and 'sim_mode' are kept for compatibility but not used in training.
    switch lower(action)
        case 'train'
            % varargin 包含: X_train, y_train, means, stds, K, mode, c_max, sim_mode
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
    % Inputs:
    %   X_train, y_train: 训练数据与标签
    %   means, stds: 高斯参数
    %   K: 类别数
    %   mode: (兼容性参数，本函数忽略，内部强制使用统计方法)
    %   c_max: 最大簇数
    %   sim_mode: (兼容性参数，本函数忽略，内部使用 Pearson 相关系数)
    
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
        
        % --- 1.2 计算确定性 (Q) - 使用 Fisher Score ---
        mu_global = mean(means(:, f));
        sb = sum((means(:, f) - mu_global).^2);
        sw = sum(stds(:, f).^2);
        
        if sw < 1e-12, sw = 1e-12; end 
        Q_f(f) = sb / sw;
    end
    
    % 归一化 Q_f
    if max(Q_f) > min(Q_f)
        Q_f = (Q_f - min(Q_f)) / (max(Q_f) - min(Q_f));
    else
        Q_f = ones(size(Q_f)); 
    end
    
    % --- 1.3 综合权重 ---
    base_w = (alpha_f + 1e-6) .* (Q_f + 1e-6);
    
    %% Step 2: 计算特征相似度 (Similarity)
    R = corr(X_train); % N x N 相关矩阵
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
    % 将传入的 mode 存入，防止后续 compress 报错（虽然 compress 其实也不用）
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