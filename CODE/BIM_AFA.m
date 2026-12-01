function varargout = BIM_AFA(action, varargin)
% BIM_AFA - MATLAB implementation of BIM-AFA
%
% 改进版：使用了严格的嵌套映射高斯 BPA 生成方法（支持 2^K-1 个焦元）

    switch lower(action)
        case 'train'
            model = train_bim_afa(varargin{:});
            varargout{1} = model;
        case 'apply'
            X_new = apply_bim_afa(varargin{:});
            varargout{1} = X_new;
        otherwise
            error('Unknown action. Use ''train'' or ''apply''.');
    end
end

%% ========================= Train =========================
function model = train_bim_afa(X_train, y_train)
    X_train = double(X_train);
    y_train = y_train(:);
    [n, m] = size(X_train);
    
    classes = unique(y_train, 'stable');
    K = numel(classes);
    NN = 2^K - 1; % 证据理论幂集大小（非空子集数）

    % -------- Step 0: z-score normalization --------
    mu = mean(X_train, 1);
    sigma = std(X_train, 0, 1);
    sigma(sigma < 1e-12) = 1;
    Xn = (X_train - mu) ./ sigma;

    % -------- Step 1: build Gaussian models --------
    class_means = zeros(K, m);
    class_stds  = zeros(K, m);
    for c = 1:K
        idx = (y_train == classes(c));
        Xc = Xn(idx, :);
        class_means(c, :) = mean(Xc, 1);
        class_stds(c, :)  = std(Xc, 0, 1);
    end
    class_stds(class_stds < 1e-6) = 1e-6;

    % -------- Step 2: average BPAs on training set --------
    % BPA 格式: 1 x (2^K - 1)
    avg_bpa = zeros(m, NN);
    for i = 1:n
        bpa_i = generate_sample_bpas(Xn(i, :), class_means, class_stds);
        avg_bpa = avg_bpa + bpa_i;
    end
    avg_bpa = avg_bpa / n;

    % -------- Step 3: FBIM-inspired attribute weights --------
    fb_entropy = zeros(m, 1);
    for j = 1:m
        fb_entropy(j) = entropy_safe(avg_bpa(j, :));
    end

    div_val = zeros(m, 1);
    for j = 1:m
        acc = 0;
        for k = 1:m
            if k ~= j
                acc = acc + js_divergence(avg_bpa(j, :), avg_bpa(k, :));
            end
        end
        if m > 1
            div_val(j) = acc / (m - 1);
        else
            div_val(j) = 0;
        end
    end

    % Normalize to obtain IQF and Sim
    sum_entropy = sum(fb_entropy);
    if sum_entropy < 1e-12
        IQF = ones(m,1) / m;
    else
        IQF = 1 - fb_entropy / sum_entropy;
    end

    sum_div = sum(div_val);
    if sum_div < 1e-12
        Sim = ones(m,1);
    else
        Sim = 1 - div_val / sum_div;
    end

    % SE (Separability) 代理计算：单类差异越大越好，多元素/全集质量越小越好
    SE = zeros(m,1);
    for j = 1:m
        singleton_mass = avg_bpa(j, 1:K);
        non_singleton_mass = sum(avg_bpa(j, K+1:end)); % 所有二元及以上子集代表不确定性
        man_proxy = sum(abs(singleton_mass - mean(singleton_mass))) + non_singleton_mass;
        SE(j) = 1 - 0.5 * man_proxy - (1 - IQF(j));
    end
    SE = min(max(SE, 0), 1);

    % Weight formula inspired by Eq. (23)
    w = 0.5 * (Sim + (Sim .* exp(SE - Sim)));
    w = min(max(w, 0), 1);

    % -------- Step 4: enumerate subsets and choose non-dominant --------
    % 注意：如果 m(特征数) 超过 15，这里会发生指数爆炸！
    subsets = enumerate_subsets(m);
    num_subsets = numel(subsets);
    
    subset_iqf = zeros(num_subsets, 1);
    subset_sim = zeros(num_subsets, 1);
    for s = 1:num_subsets
        idx = subsets{s};
        bpa_s = weighted_average_bpa(avg_bpa(idx, :), w(idx));
        subset_iqf(s) = 1 - entropy_safe(bpa_s) / max(sum_entropy, 1e-12);
        subset_sim(s) = mean(Sim(idx));
    end

    is_dominated = false(num_subsets, 1);
    for i1 = 1:num_subsets
        for i2 = 1:num_subsets
            if i1 == i2
                continue;
            end
            if (subset_sim(i1) <= subset_sim(i2)) && (subset_iqf(i1) <= subset_iqf(i2)) ...
                    && ((subset_sim(i1) < subset_sim(i2)) || (subset_iqf(i1) < subset_iqf(i2)))
                is_dominated(i1) = true;
                break; % 核心短路优化
            end
        end
    end

    nd_idx = find(~is_dominated);
    nd_subsets = subsets(nd_idx);

    % -------- Package model --------
    model = struct();
    model.mu = mu;
    model.sigma = sigma;
    model.classes = classes;
    model.class_means = class_means;
    model.class_stds = class_stds;
    model.avg_bpa = avg_bpa;
    model.w = w;
    model.nd_subsets = nd_subsets;
end

%% ========================= Apply =========================
function X_new = apply_bim_afa(X, model)
    X = double(X);
    Xn = (X - model.mu) ./ model.sigma;
    n = size(Xn, 1);
    num_new = numel(model.nd_subsets);
    X_new = zeros(n, num_new);
    for s = 1:num_new
        idx = model.nd_subsets{s};
        ws = model.w(idx);
        ws = ws(:)';
        denom = sum(ws);
        if denom < 1e-12
            ws = ones(size(ws)) / numel(ws);
            denom = 1;
        end
        X_new(:, s) = (Xn(:, idx) * ws') / denom;
    end
end

%% ========================= BPA generation (Call Gaussian_BPA) =========================
function bpas = generate_sample_bpas(x_row, class_means, class_stds)
    [K, m] = size(class_means);
    NN = 2^K - 1;
    bpas = zeros(m, NN);
    
    for j = 1:m
        g = zeros(1, K);
        x = x_row(j);
        % 计算该属性下样本到各类高斯模型的响应值
        for c = 1:K
            mu = class_means(c, j);
            sd = class_stds(c, j);
            g(c) = exp(-((x - mu)^2) / (2 * sd^2));
        end
        % 直接调用用户提供的嵌套映射高斯生成方法
        bpas(j, :) = Gaussian_BPA(K, g);
    end
end

%% ========================= Helper: weighted BPA for a subset =========================
function bpa_s = weighted_average_bpa(bpa_mat, weights)
    weights = weights(:);
    denom = sum(weights);
    if denom < 1e-12
        weights = ones(size(weights));
        denom = sum(weights);
    end
    bpa_s = (weights' * bpa_mat) / denom;
    bpa_s = bpa_s / max(sum(bpa_s), 1e-12);
end

%% ========================= Helper: enumerate all non-empty subsets =========================
function subsets = enumerate_subsets(m)
    total = 2^m - 1;
    subsets = cell(total, 1);
    for mask = 1:total
        subsets{mask} = find(bitget(mask, 1:m));
    end
end

%% ========================= Helper: safe entropy =========================
function h = entropy_safe(p)
    p = p(:)';
    p = p / max(sum(p), 1e-12);
    p = max(p, 1e-12);
    h = -sum(p .* log(p));
end

%% ========================= Helper: Jensen-Shannon divergence =========================
function d = js_divergence(p, q)
    p = p(:)' / max(sum(p), 1e-12);
    q = q(:)' / max(sum(q), 1e-12);
    p = max(p, 1e-12);
    q = max(q, 1e-12);
    m = 0.5 * (p + q);
    d = 0.5 * sum(p .* log(p ./ m)) + 0.5 * sum(q .* log(q ./ m));
end