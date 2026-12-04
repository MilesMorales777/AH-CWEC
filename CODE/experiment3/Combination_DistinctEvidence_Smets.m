%% ================== Combination_DistinctEvidence_Smets ==================
function m_AB = Combination_DistinctEvidence_Smets(mA, mB, m0)
% COMBINATION_DISTINCTEVIDENCE_SMETS
% MATLAB implementation of the evidence combination method based on
% the concept of distinct evidence introduced by Smets (1992).
%
% Reference:
%   Smets, P. (1992). The Concept of Distinct Evidence.
%
% Inputs:
%   mA, mB: Basic belief assignment (BBA) vectors of length 2^K,
%           including the empty set.
%           The first index corresponds to the empty set,
%           and the last index corresponds to the full frame of
%           discernment.
%
%   m0:     Shared-source BBA vector of length 2^K, representing
%           the common information underlying mA and mB.
%           If omitted or empty, m0 defaults to a vacuous belief
%           assignment, corresponding to the absence of explicitly
%           modeled shared information.
%
% Output:
%   m_AB:   Combined BBA obtained by removing the duplicated
%           contribution of the shared evidence source.
%
% Note:
%   The combination is performed in the commonality domain.
%   The resulting BBA remains unnormalized in accordance with
%   the Transferable Belief Model (TBM).
%
%   All BBA vectors are assumed to follow binary power-set ordering.

    % Validate the input length and ensure that the representation
    % includes the empty set.
    % The vector length must be an integer power of two.
    nF = length(mA);
    K = round(log2(nF));

    if 2^K ~= nF
        error('The input BBA vectors must have length 2^K, including the empty set.');
    end

    % If the shared-source BBA m0 is not provided, use a vacuous
    % belief assignment to represent the absence of shared information.
    if nargin < 3 || isempty(m0)
        m0 = zeros(1, nF);

        % Assign the entire belief mass to the full frame of discernment
        m0(end) = 1;
    end

    % ================== 1. Commonality Function Transformation ==================

    % Convert the BBAs into commonality functions using
    % the fast Mobius superset summation transform.
    %
    % Following the matrix decomposition D = Q * Lambda * Q^(-1),
    % the commonality values correspond to the diagonal elements
    % of Lambda.
    qA = BBA_to_Commonality(mA, K);
    qB = BBA_to_Commonality(mB, K);
    q0 = BBA_to_Commonality(m0, K);

    % ================== 2. Shared Information Removal and Combination ==================

    % Perform shared information removal and evidence combination
    % in the commonality domain according to:
    %
    %   q_AB(A) = q_A(A) * q_B(A) / q_0(A)
    %
    % Dividing by the commonality function of the shared source
    % removes its duplicated contribution to the combined evidence.
    q_AB = zeros(1, nF);

    for i = 1:nF
        if q0(i) < 1e-12

            % Numerical safeguard against division by zero
            % or an excessively small commonality value.
            %
            % When the shared-source commonality is below the
            % prescribed threshold, set the corresponding combined
            % commonality value to zero.
            q_AB(i) = 0;
        else

            % Combine the commonality values while removing
            % the duplicated contribution of the shared source
            q_AB(i) = (qA(i) * qB(i)) / q0(i);
        end
    end

    % ================== 3. Reconstruction of the Combined BBA ==================

    % Recover the combined mass function from its commonality
    % representation using the inverse fast Mobius transform
    m_AB = Commonality_to_BBA(q_AB, K);

    % In accordance with the Transferable Belief Model (TBM),
    % no Dempster-style conflict normalization is performed.
    %
    % The first component, m_AB(1), represents the belief mass
    % assigned to the empty set, which retains the conflict mass
    % within the unnormalized belief structure.
end


%% ================== Helper: Fast Mobius Superset Summation Transform ==================
function q = BBA_to_Commonality(m, K)
% BBA_TO_COMMONALITY
% Convert a basic belief assignment into its corresponding
% commonality function using the fast superset summation transform.
%
% Definition:
%   q(A) = sum_{B superset of A} m(B)
%
% Inputs:
%   m: Basic belief assignment vector defined over the complete
%      power set, including the empty set.
%
%   K: Cardinality of the frame of discernment.
%
% Output:
%   q: Commonality function vector.

    % Determine the number of subsets in the power set
    nF = length(m);

    % Initialize the commonality vector
    q = m;

    % Perform the fast superset summation transform
    % along each binary dimension
    for i = 1:K

        % Determine the step size for the current binary dimension
        step = 2^(i-1);

        % Traverse the corresponding blocks of the power-set vector
        for j = 0:(2^i):nF-1

            for k = 1:step

                % Accumulate the mass contributions of supersets
                % into their corresponding subsets.
                %
                % A binary digit of one indicates the inclusion
                % of the corresponding elementary hypothesis.
                q(j + k) = q(j + k) + q(j + k + step);
            end
        end
    end
end


%% ================== Helper: Inverse Fast Mobius Transform ==================
function m = Commonality_to_BBA(q, K)
% COMMONALITY_TO_BBA
% Reconstruct a basic belief assignment from its commonality
% function using the inverse fast Mobius transform.
%
% Definition:
%   m(A) = sum_{B superset of A} (-1)^|B \ A| * q(B)
%
% Inputs:
%   q: Commonality function vector defined over the complete
%      power set, including the empty set.
%
%   K: Cardinality of the frame of discernment.
%
% Output:
%   m: Reconstructed basic belief assignment vector.

    % Determine the number of subsets in the power set
    nF = length(q);

    % Initialize the reconstructed mass vector
    m = q;

    % Perform the inverse fast Mobius transform
    % along each binary dimension
    for i = 1:K

        % Determine the step size for the current binary dimension
        step = 2^(i-1);

        % Traverse the corresponding blocks of the power-set vector
        for j = 0:(2^i):nF-1

            for k = 1:step

                % Subtract the contributions of the corresponding
                % supersets according to Mobius inversion
                m(j + k) = m(j + k) - m(j + k + step);
            end
        end
    end
end