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
