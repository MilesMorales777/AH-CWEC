%% ================== Combination_DistinctEvidence_Smets 算法 ==================
function m_AB = Combination_DistinctEvidence_Smets(mA, mB, m0)
% COMBINATION_DISTINCTEVIDENCE_SMETS 严格复现 Smets (1992) 的关联证据融合算法
% 论文来源: The Concept of Distinct Evidence
% 
% 输入参数:
%   mA, mB : 长度为 2^K 的 BBA 向量（包含空集）。索引 1 对应空集 \emptyset，索引 end 对应全集 \Omega。
%   m0     : 长度为 2^K 的共享源 BBA 向量。它代表了 mA 和 mB 之间的关联性。
%            如果不提供 m0，则默认它们是完全独立的（m0 为 Vacuous belief function）。
%
% 输出参数:
%   m_AB   : 剥离了共享冗余信息后，融合得到的新 BBA 向量。

    % 检查输入长度，确保包含空集 (长度必须是 2 的整数次幂)
    nF = length(mA);
    K = round(log2(nF)); 
    if 2^K ~= nF
        error('根据 TBM 开放世界假设，输入的 BBA 向量长度必须是 2^K (包含空集)。');
    end
    
    % 如果未提供共享源 m0，则默认证据完全独立 (Distinct Evidence)
    % 依据论文，独立的定义是 m0 为空信度函数 (Vacuous belief function)
    if nargin < 3 || isempty(m0)
        m0 = zeros(1, nF);
        m0(end) = 1; % 只有全集 \Omega 的信度为 1
    end
    
    % 1. 利用快速莫比乌斯变换将 BBA 转换为 Commonality Function (q 函数)
    % 依据论文 D = Q * \Lambda * Q^-1 的思想，q 函数对应对角矩阵 \Lambda 的元素
    qA = BBA_to_Commonality(mA, K);
    qB = BBA_to_Commonality(mB, K);
    q0 = BBA_to_Commonality(m0, K);
    
    % 2. 在 Commonality 空间中进行关联剥离与融合
    % 依据论文推导: q_AB(A) = (q_A(A) * q_B(A)) / q_0(A)
    q_AB = zeros(1, nF);
    for i = 1:nF
        if q0(i) < 1e-12
            % 为防止浮点误差导致除以 0。当 q0(i) 为 0 时，说明共享源绝对不支持该超集
            q_AB(i) = 0; 
        else
            q_AB(i) = (qA(i) * qB(i)) / q0(i);
        end
    end
    
    % 3. 利用逆快速莫比乌斯变换将融合后的 q 函数还原为 BBA (m 函数)
    m_AB = Commonality_to_BBA(q_AB, K);
    
    % 遵循论文的 Open World Assumption (OWA)，在此处绝对不进行 D-S 冲突归一化 (1-K) 操作
    % m_AB(1) 即为 m(\emptyset)，代表系统中的未知冲突或开放世界中的未知目标
end

%% ================== 辅助函数：快速莫比乌斯正变换 (FMT) ==================
function q = BBA_to_Commonality(m, K)
    % 计算 Commonality Function: q(A) = sum_{B \supseteq A} m(B)
    nF = length(m);
    q = m;
    for i = 1:K
        step = 2^(i-1);
        for j = 0:(2^i):nF-1
            for k = 1:step
                % 将超集的质量累加到子集上 (二进制位上为 1 代表包含该元素)
                q(j + k) = q(j + k) + q(j + k + step);
            end
        end
    end
end

%% ================== 辅助函数：快速莫比乌斯逆变换 (IFMT) ==================
function m = Commonality_to_BBA(q, K)
    % 将 q 函数还原为 BBA: m(A) = sum_{B \supseteq A} (-1)^|B \ A| q(B)
    nF = length(q);
    m = q;
    for i = 1:K
        step = 2^(i-1);
        for j = 0:(2^i):nF-1
            for k = 1:step
                % 根据莫比乌斯反演定理减去超集的成分
                m(j + k) = m(j + k) - m(j + k + step);
            end
        end
    end
end