function varargout = LBBFSA(action, varargin)
% LBBFSA -- Local Belief-Based Feature Selection Algorithm
%
% Paper-aligned implementation (Updated):
%   - lambda is searched on [0,1] with step 0.1 by default.
%   - FIXED: Neighborhood relation is built strictly according to Definition 4.1
%            (element-wise absolute difference <= lambda across all selected features).
%   - Forward greedy search + minimal reduct pruning (kept as requested).
%   - Added Gaussian_BPA generation method.
%
% Usage:
%   model = LBBFSA('train', X_train, y_train)
%   model = LBBFSA('train', X_train, y_train, lambda_grid)
%   Selected_CBPA = LBBFSA('select', CBPA, model)
%   BPA = LBBFSA('generate_bpa', K, A)  <-- 新增接口调用您的 BPA 方法

    switch lower(action)
        case 'train'
            model = train_lbbfsa(varargin{:});
            varargout{1} = model;
        case 'select'
            Selected_CBPA = apply_lbbfsa(varargin{:});
            varargout{1} = Selected_CBPA;
        case 'generate_bpa'
            % 暴露新增的 BPA 生成方法
            BPA = Gaussian_BPA(varargin{:});
            varargout{1} = BPA;
        otherwise
            error('Unknown action. Use ''train'', ''select'', or ''generate_bpa''.');
    end
end

%% ========================= 1. 训练阶段 =========================
function model = train_lbbfsa(X_train, y_train, lambda_grid)
    X_train = double(X_train);
    y_train = y_train(:);
    if nargin < 3 || isempty(lambda_grid)
        lambda_grid = 0:0.1:1;
    end
    lambda_grid = unique(lambda_grid(:)');
    [~, m] = size(X_train);
    all_results = struct( ...
        'lambda', cell(numel(lambda_grid),1), ...
        'selected_idx', cell(numel(lambda_grid),1), ...
        'num_selected', cell(numel(lambda_grid),1), ...
        'bel_full', cell(numel(lambda_grid),1), ...
        'bel_selected', cell(numel(lambda_grid),1));
    
    % 评价准则：
    % 1) bel_selected 最大
    % 2) 若并列，选特征数更少的
    % 3) 若再并列，选更小的 lambda
    best_score = -inf;
    best_num_selected = inf;
    best_lambda = inf;
    best_result = [];
    
    for i = 1:numel(lambda_grid)
        lambda = lambda_grid(i);
        result_i = run_single_lambda(X_train, y_train, lambda);
        all_results(i).lambda = lambda;
        all_results(i).selected_idx = result_i.selected_idx;
        all_results(i).num_selected = result_i.num_selected;
        all_results(i).bel_full = result_i.bel_full;
        all_results(i).bel_selected = result_i.bel_selected;
        score = result_i.bel_selected;
        num_selected = result_i.num_selected;
        
        is_better = false;
        if score > best_score + 1e-12
            is_better = true;
        elseif abs(score - best_score) <= 1e-12
            if num_selected < best_num_selected
                is_better = true;
            elseif num_selected == best_num_selected && lambda < best_lambda
                is_better = true;
            end
        end
        if is_better
            best_score = score;
            best_num_selected = num_selected;
            best_lambda = lambda;
            best_result = result_i;
        end
    end
    model = best_result;
    model.lambda_grid = lambda_grid;
    model.search_results = all_results;
end

function result = run_single_lambda(X_train, y_train, lambda)
    [~, m] = size(X_train);
    tol = 1e-12;
    A = 1:m;
    
    % 全特征集信度
    bel_full = class_belief_lambda(X_train, y_train, A, lambda);
    
    % 初始化
    B = [];
    remaining = A;
    bel_current = class_belief_lambda(X_train, y_train, B, lambda);
    
    % ---------- 前向贪婪搜索 ----------
    while ~isempty(remaining) && (bel_current < bel_full - tol)
        cand_bel = -inf(1, numel(remaining));
        for t = 1:numel(remaining)
            a = remaining(t);
            cand_bel(t) = class_belief_lambda(X_train, y_train, [B, a], lambda);
        end
        % 若有特征可直接达到全集信度，优先选取
        hit = find(abs(cand_bel - bel_full) <= tol, 1, 'first');
        if ~isempty(hit)
            B = [B, remaining(hit)];
            bel_current = cand_bel(hit);
            break;
        end
        [bel_best, best_pos] = max(cand_bel);
        if isempty(best_pos) || ~isfinite(bel_best)
            break;
        end
        B = [B, remaining(best_pos)];
        remaining(best_pos) = [];
        bel_current = bel_best;
    end
    
    % ---------- 最小约简剪枝（按要求保留） ----------
    changed = true;
    while changed && numel(B) > 1
        changed = false;
        for k = 1:numel(B)
            trial = B;
            trial(k) = [];
            if abs(class_belief_lambda(X_train, y_train, trial, lambda) - bel_full) <= tol
                B = trial;
                changed = true;
                break;
            end
        end
    end
    
    result = struct();
    result.selected_idx = sort(B);
    result.lambda = lambda;
    result.bel_full = bel_full;
    result.bel_selected = class_belief_lambda(X_train, y_train, B, lambda);
    result.num_selected = numel(B);
end

%% ========================= 2. 选择阶段 =========================
function Selected_CBPA = apply_lbbfsa(CBPA, model)
    selected_idx = model.selected_idx;
    Selected_CBPA = CBPA(selected_idx, :);
end

%% ========================= 3. 信度计算 (已修复距离定义) =========================
function bel_d = class_belief_lambda(X, y, feat_idx, lambda)
% 计算 Bel_B^lambda(d)
%
% 严格遵循 Definition 4.1：
% 只有当两个样本在 *所有被选特征* 上的绝对距离均 <= lambda 时，才互为邻域。
    n = size(X, 1);
    classes = unique(y, 'stable');
    
    if isempty(feat_idx)
        if numel(classes) == 1
            bel_d = 1;
        else
            bel_d = 0;
        end
        return;
    end
    
    Xsub = X(:, feat_idx);
    
    % 初始化关系矩阵为全 1 (true)
    R = true(n, n);
    
    % 逐特征进行切比雪夫距离（超立方体）判断
    for f = 1:size(Xsub, 2)
        % 计算当前特征下，所有样本对的绝对差值
        dist_f = abs(Xsub(:, f) - Xsub(:, f)');
        % 求交集：只有在当前特征下距离也符合要求的，才保留 true
        R = R & (dist_f <= lambda);
    end
    
    total_lower = 0;
    for c = 1:numel(classes)
        class_mask = (y == classes(c));
        % 邻域完全属于该类
        lower_mask = ~any(R(:, ~class_mask), 2);
        % 只统计本类样本
        lower_mask = lower_mask & class_mask;
        total_lower = total_lower + sum(lower_mask);
    end
    bel_d = total_lower / n;
end

%% ========================= 4. 您提供的 BPA 生成方法 =========================
function BPA = Gaussian_BPA(K, A)
% Gaussian_BPA - Xu 高斯生成方法的通用推广，支持任意 K>=2
% K: 类别数
% A: 1×K 向量（高斯响应或已归一化的概率）
% 输出 BPA: 1×(2^K-1)，焦元顺序：
%   先所有单类 {1},{2},...,{K}，
%   再所有 2 元子集（按字典序），
%   再 3 元子集……最后 {1,2,...,K}。

    % 防止负值、全零
    A = max(A, 0);
    sA = sum(A);
    if sA <= 0
        A = ones(1, K) / K;
    else
        A = A / sA;
    end

    NN = 2^K - 1;
    BPA = zeros(1, NN);

    % 升序排序：B(1) 最小, B(K) 最大（与 Xu 原代码一致）
    [B, index] = sort(A);     % B:1×K, index:1×K
    best_cls    = index(K);
    second_cls  = index(K-1);

    % Xu 思想推广：
    %  - 最大值 → 对应单类
    %  - 次大值 → 对应二元集合 {best, second}
    %  - 其余 → 全框架 {1,...,K}
    mass_single = B(K);
    if K >= 2
        mass_pair  = B(K-1);
    else
        mass_pair  = 0;
    end
    if K > 2
        mass_frame = sum(B(1:K-2));
    else
        mass_frame = 0;
    end

    % 单类索引就是 1..K
    BPA(best_cls) = BPA(best_cls) + mass_single;

    % 二元集合 {i,j} 的索引（保持 {1,2},{1,3},...,{K-1,K} 顺序）
    i = min(best_cls, second_cls);
    j = max(best_cls, second_cls);
    if i ~= j
        pair_idx = pair_index(i, j, K);
        BPA(pair_idx) = BPA(pair_idx) + mass_pair;
    else
        % 理论上不应发生，防御用
        mass_frame = mass_frame + mass_pair;
    end

    % 整个识别框架 {1,2,...,K} 的索引始终是最后一个
    frame_idx = NN;
    BPA(frame_idx) = BPA(frame_idx) + mass_frame;

    % 最终归一化（防数值误差）
    sB = sum(BPA);
    if sB > 0
        BPA = BPA / sB;
    else
        BPA = ones(1, NN) / NN;
    end
end

% ===== 内部工具：二元子集 {i,j} 的索引（与 K=3 时代码兼容） =====
function idx = pair_index(i, j, K)
    % 假设 1 <= i < j <= K
    % 索引规则：
    %   1..K: 单类
    %   K+1..K+C(K,2): 二元集合（按字典序）
    %
    % 计算在所有二元子集中的偏移量
    combos_before = 0;
    % 所有首元素 < i 的二元组合
    for a = 1:(i-1)
        combos_before = combos_before + (K - a);
    end
    % 首元素为 i，且第二元素 < j 的组合
    combos_before = combos_before + (j - i - 1);

    idx = K + combos_before + 1;
end