%% ================== CDRC (谨慎 Dempster 组合规则) ==================
function [m_cautious_norm, m_cautious_unnorm, w_cautious] = CDRC(BPA_matrix)
% CDRC 严格复现 Thierry Denoeux (2008) 提出的谨慎合取规则 (Cautious Conjunctive Rule)
% 及其归一化版本 (Normalized Cautious Rule)

    [M, nF] = size(BPA_matrix);
    is_reduced = false;
    
    % 1. 自动推断辨识框架大小 K，并智能补齐空集 \emptyset
    K_test = log2(nF);
    if mod(K_test, 1) ~= 0
        if mod(log2(nF + 1), 1) == 0
            is_reduced = true;
            K = log2(nF + 1);
            BPA_matrix = [zeros(M, 1), BPA_matrix]; % 在首位补齐空集 \emptyset
        else
            error('输入矩阵的列数必须是 2^K 或 2^K-1');
        end
    else
        K = K_test;
    end
    
    nF_full = 2^K;

    % 2. 确保所有证据非教条 (Nondogmatic)
    epsilon = 1e-12;
    for i = 1:M
        if BPA_matrix(i, end) < epsilon
            BPA_matrix(i, :) = BPA_matrix(i, :) * (1 - epsilon);
            BPA_matrix(i, end) = BPA_matrix(i, end) + epsilon;
        end
    end

    % 3. 规范合取分解 (Canonical Conjunctive Decomposition)
    ln_w_matrix = zeros(M, nF_full);
    for i = 1:M
        m = BPA_matrix(i, :);
        q = FMT_superset_sum(m, K);
        q(q < 1e-15) = 1e-15; 
        
        ln_w = FMT_superset_inv(-log(q), K);
        ln_w_matrix(i, :) = ln_w;
    end

    % 4. 谨慎合取规则核心 (Cautious Rule)
    ln_w_cautious = min(ln_w_matrix, [], 1);
    ln_w_cautious(end) = -sum(ln_w_cautious(1:end-1));

    % 5. 逆向还原为最终的 BBA
    y_cautious = FMT_superset_sum(ln_w_cautious, K);
    q_cautious = exp(-y_cautious);
    
    m_cautious_unnorm = FMT_superset_inv(q_cautious, K);
    m_cautious_unnorm(m_cautious_unnorm < 1e-14) = 0;
    
    w_cautious = exp(ln_w_cautious(1:end-1));

    % 6. 归一化 (Normalized Cautious Rule) - 【修复：引入安全兜底机制】
    m_cautious_norm = m_cautious_unnorm;
    conflict_mass = m_cautious_norm(1);
    
    if conflict_mass < 1 - 1e-7  % 引入浮点容差，防止精度溢出
        % 正常归一化
        k_norm = 1 / (1 - conflict_mass);
        m_cautious_norm = m_cautious_norm * k_norm;
        m_cautious_norm(1) = 0; 
    else
        % 触发 Zadeh 悖论时的安全降级处理：退化为无知状态 (Vacuous Belief)
        % 取消警告弹窗，直接将信度全部分配给未知框架 \Omega
        m_cautious_norm = zeros(1, nF_full);
        m_cautious_norm(end) = 1; 
    end

    % 7. 恢复您原始的矩阵输出维度
    if is_reduced
        m_cautious_norm = m_cautious_norm(2:end);
        m_cautious_unnorm = m_cautious_unnorm(2:end);
    end
end

%% ================== 辅助函数：快速莫比乌斯超集求和变换 ==================
function y = FMT_superset_sum(x, K)
    y = x;
    for i = 1:K
        step = 2^(i-1);
        for j = 0:(2^i):(2^K - 1)
            for k = 1:step
                y(j + k) = y(j + k) + y(j + k + step);
            end
        end
    end
end

%% ================== 辅助函数：快速莫比乌斯超集逆变换 ==================
function x = FMT_superset_inv(y, K)
    x = y;
    for i = 1:K
        step = 2^(i-1);
        for j = 0:(2^i):(2^K - 1)
            for k = 1:step
                x(j + k) = x(j + k) - x(j + k + step);
            end
        end
    end
end