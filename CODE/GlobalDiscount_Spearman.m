%% ================== GlobalDiscount_Spearman 算法 ==================
function [fused_BPA, alpha_S, discounted_BPA] = GlobalDiscount_Spearman(data, BPA_matrix)
% GLOBALDISCOUNT_SPEARMAN 复现基于 Spearman 秩相关系数的相依证据融合算法
% 支持智能重载: 若 data 为 1xM 向量，则视为已计算好的 alpha_S 以加速循环。
    
    [M, nF] = size(BPA_matrix);
    
    % 1. 智能判断：是传入原始数据计算相关系数，还是直接传入已算好的 alpha_S
    if size(data, 1) == 1 && size(data, 2) == M
        alpha_S = data; 
    else
        % 依据论文计算 Spearman 秩相关系数
        % 使用 MATLAB 内置的 corr 函数计算 Spearman 相关系数矩阵
        R_spearman = corr(data, 'type', 'Spearman');
        
        % 计算相依度 (依赖度)，取相关系数的绝对值
        % 依据论文: d_{sx,sy} = |r_{sx,sy}|
        D = abs(R_spearman);
        
        % 计算每个证据的总相依度
        % 依据论文 Eq. (12): T_{Si} = sum(d_{Si,Sk})
        T_S = sum(D, 1); 
        
        % 计算折扣系数
        % 依据论文 Eq. (13): alpha_{Si} = 1 / T_{Si}
        alpha_S = 1 ./ T_S; 
    end

    % 2. 依据公式(4) 对 BPA 进行全局打折
    discounted_BPA = zeros(M, nF);
    for i = 1:M
        alpha = alpha_S(i);
        m_original = BPA_matrix(i, :);
        
        % 对于明确的命题 A
        discounted_BPA(i, 1:nF-1) = alpha .* m_original(1:nF-1);
        
        % 对于未辨识框架 U (位于第 nF 列)
        discounted_BPA(i, nF) = 1 - alpha + alpha * m_original(nF);
    end
    
    % 3. 序列化融合 (完美接入你的 DS_matrix_combination)
    % 根据幂集尺寸 nF 反推辨识框架大小 FOD (即类别数 K)
    % 因为 nF = 2^K - 1，所以 K = log2(nF + 1)
    FOD = round(log2(nF + 1)); 
    
    fused_BPA = discounted_BPA(1, :);
    for i = 2:M
        % 调用你提供的 DS_matrix_combination 函数
        fused_BPA = DS_matrix_combination(FOD, fused_BPA, discounted_BPA(i, :));
    end
end