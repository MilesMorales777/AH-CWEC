%% ================== Aggregation_NonIndependent_BeliefStructures ==================
function [best_fused_BPA, best_seq, best_metrics, all_results] = Aggregation_NonIndependent_BeliefStructures(BPA_matrix, lambda_matrix)
% AGGREGATION_NONINDEPENDENT_BELIEFSTRUCTURES 严格复现 Yager (2009) 的非独立证据融合算法
% 包含 O(M!) 严格遍历与高维启发式降维机制

    [M, nF] = size(BPA_matrix);
    K = round(log2(nF + 1)); 
    
    % ================== 1. 算法适用前提校验 ==================
    if size(lambda_matrix, 1) ~= M || size(lambda_matrix, 2) ~= M
        error('独立度矩阵 lambda_matrix 的维度必须是 M x M。');
    end
    if any(lambda_matrix(:) < 0) || any(lambda_matrix(:) > 1)
        error('独立度矩阵的元素必须在 [0, 1] 之间。');
    end

    % ================== 2. 序列生成 (智能降维防崩溃) ==================
    if M <= 6
        % 当特征数较少时，执行严格的 M! 穷举遍历
        all_seqs = perms(1:M); 
    else
        % 当特征数 > 6 时，执行 Yager 论文 Section 13 建议的启发式降维
        % 策略：计算单特征 BPA 的信息量 (Sp + G)，按信息量从大到小排序作为唯一融合序列
        base_scores = zeros(1, M);
        for i = 1:M
            [Sp, ~, G] = Calculate_Metrics(BPA_matrix(i, :), K);
            base_scores(i) = Sp + G;
        end
        [~, heuristic_seq] = sort(base_scores, 'descend');
        all_seqs = heuristic_seq; % 仅保留 1 条最优序列
    end
    
    num_seqs = size(all_seqs, 1);
    
    all_results = struct('seq', cell(num_seqs, 1), 'fused_BPA', cell(num_seqs, 1), ...
                         'Sp', cell(num_seqs, 1), 'H', cell(num_seqs, 1), ...
                         'G', cell(num_seqs, 1), 'Score', cell(num_seqs, 1));
                     
    % ================== 3. 执行序列组合与度量计算 ==================
    for s = 1:num_seqs
        current_seq = all_seqs(s, :);
        
        % 3.1 迭代计算当前序列的折扣系数 delta
        delta = zeros(1, M);
        delta(current_seq(1)) = 1; 
        
        for j = 2:M
            idx_j = current_seq(j);
            vals = zeros(1, j-1);
            for k = 1:j-1
                idx_k = current_seq(k);
                vals(k) = max(1 - delta(idx_k), lambda_matrix(idx_k, idx_j));
            end
            delta(idx_j) = min(vals);
        end
        
        % 3.2 依据 "Significance Weighting" 进行信度打折
        discounted_BPA = zeros(M, nF);
        for i = 1:M
            alpha = delta(i);
            m_original = BPA_matrix(i, :);
            discounted_BPA(i, 1:nF-1) = alpha .* m_original(1:nF-1);
            discounted_BPA(i, nF) = 1 - alpha + alpha * m_original(nF);
        end
        
        % 3.3 依序融合
        m_fused = discounted_BPA(current_seq(1), :);
        for j = 2:M
            m_fused = DS_matrix_combination(K, m_fused, discounted_BPA(current_seq(j), :));
        end
        
        % 3.4 核心度量计算
        [Sp, H, G] = Calculate_Metrics(m_fused, K);
        
        all_results(s).seq = current_seq;
        all_results(s).fused_BPA = m_fused;
        all_results(s).Sp = Sp;
        all_results(s).H = H;
        all_results(s).G = G;
        all_results(s).Score = Sp + G; 
    end
    
    % ================== 4. 序列择优 ==================
    scores = [all_results.Score];
    [~, best_idx] = max(scores);
    
    best_fused_BPA = all_results(best_idx).fused_BPA;
    best_seq = all_results(best_idx).seq;
    best_metrics = struct('Sp', all_results(best_idx).Sp, ...
                          'H', all_results(best_idx).H, ...
                          'G', all_results(best_idx).G);
end

%% ================== 辅助函数：不确定性度量计算 ==================
function [Sp, H, G] = Calculate_Metrics(m, K)
    nF = length(m);
    cardinality = zeros(1, nF);
    for i = 1:nF
        cardinality(i) = sum(dec2bin(i) == '1'); 
    end
    
    Sp = 1 - (1 / (K - 1)) * sum(m .* (cardinality - 1));
    
    Pl = zeros(1, nF);
    for j = 1:nF
        if m(j) > 0
            intersect_mask = bitand(1:nF, j) > 0;
            Pl(j) = sum(m(intersect_mask));
        end
    end
    
    H = 0;
    for j = 1:nF
        if m(j) > 0 && Pl(j) > 0
            H = H - m(j) * log(Pl(j));
        end
    end
    G = 1 - H / log(K);
end