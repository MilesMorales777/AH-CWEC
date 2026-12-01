%% ================== GlobalDiscount_MI 算法 ==================
function [fused_BPA, alpha_S, discounted_BPA] = GlobalDiscount_MI(data, BPA_matrix)
% GLOBALDISCOUNT_MI 严格复现基于互信息的相依证据融合算法
% 支持智能重载: 若 data 为 1xM 向量，则视为已计算好的 alpha_S 以加速循环。
    
    [M, nF] = size(BPA_matrix);
    
    % 1. 智能判断：是传入原始数据计算 MI，还是直接传入已算好的 alpha_S
    if size(data, 1) == 1 && size(data, 2) == M
        alpha_S = data; 
    else
        % 依据论文 Section III-B 计算互信息与折扣系数
        N = size(data, 1);
        Rg = zeros(M, M); 
        bins = 10;        
        
        for i = 1:M
            for j = 1:M
                if i == j
                    Rg(i, j) = 1.0; 
                else
                    X = data(:, i); Y = data(:, j);
                    [count, ~, ~] = histcounts2(X, Y, [bins, bins]);
                    Pxy = count / N; 
                    
                    Px = sum(Pxy, 2); Py = sum(Pxy, 1);
                    px_nz = Px(Px > 0); py_nz = Py(Py > 0); pxy_nz = Pxy(Pxy > 0);
                    
                    Hx = -sum(px_nz .* log(px_nz));
                    Hy = -sum(py_nz .* log(py_nz));
                    Hxy = -sum(pxy_nz .* log(pxy_nz));
                    
                    I_XY = Hx + Hy - Hxy;
                    if I_XY < 1e-12, I_XY = 0; end 
                    
                    Rg(i, j) = I_XY / sqrt(Hx * Hy);
                end
            end
        end
        T_S = sum(Rg, 1); 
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