function main_numerical()
% =========================================================================
% main_numerical
%
% Numerical Validation of AH-CWEC
%
% AH-CWEC:
% Agglomerative Hierarchical Cluster-Weighted Evidence Compression
% for Evidence Fusion
%
% Main objectives:
%   1. Verify the validity of the original seven BPAs.
%   2. Illustrate the OOF BA + MI weighting mechanism.
%   3. Perform intra-cluster weighted soft compression.
%   4. Calculate Deng entropy before and after compression.
%   5. Calculate intra-cluster Jousselme distances.
%   6. Verify the weighted barycenter property.
%   7. Compare Full D-S and AH-CWEC fusion.
%   8. Compare final pignistic probabilities.
%   9. Verify boundary consistency.
%  10. Export numerical results to Excel.
%
% IMPORTANT:
%   The cluster configuration and feature-level indicators
%   are prescribed for numerical illustration.
%
%   This example validates the compression and fusion mechanisms,
%   rather than data-driven weight estimation or nested CV.
%
% Required toolbox:
%   None.
%
% =========================================================================

clc;
close all;

fprintf('\n');
fprintf('=========================================================\n');
fprintf('           AH-CWEC Numerical Validation\n');
fprintf('=========================================================\n\n');

%% ========================================================================
% 1. Output Configuration
% =========================================================================

codePath = mfilename('fullpath');

if isempty(codePath)
    codeDir = pwd;
else
    codeDir = fileparts(codePath);
end

parentDir = fileparts(codeDir);

outputFile = fullfile( ...
    parentDir, ...
    'AH_CWEC_Numerical_Validation.xlsx');

fprintf('Code directory:\n%s\n\n', codeDir);
fprintf('Excel output:\n%s\n\n', outputFile);

%% ========================================================================
% 2. Global Configuration
% =========================================================================

tol = 1e-10;

epsilon1 = 1e-6;

%% ========================================================================
% 3. Frame of Discernment and Focal Elements
% =========================================================================

% Theta = {theta1, theta2, theta3}
%
% Focal element order:
%
%   1: {theta1}
%   2: {theta2}
%   3: {theta3}
%   4: {theta1,theta2}
%   5: {theta1,theta3}
%   6: {theta2,theta3}
%   7: Theta

K = 3;

focalSets = [
    1 0 0;
    0 1 0;
    0 0 1;
    1 1 0;
    1 0 1;
    0 1 1;
    1 1 1
];

focalNames = {
    'theta1'
    'theta2'
    'theta3'
    'theta1_theta2'
    'theta1_theta3'
    'theta2_theta3'
    'Theta'
};

F = size(focalSets, 1);

%% ========================================================================
% 4. Original Seven BPAs
% =========================================================================

% Each row corresponds to one evidence source.
% Each column corresponds to one focal element.
%
% The original numerical example is retained.

M = [
    0.42 0.12 0.05 0.15 0.10 0.03 0.13;
    0.45 0.10 0.04 0.13 0.12 0.04 0.12;
    0.40 0.14 0.06 0.14 0.08 0.05 0.13;
    0.43 0.11 0.05 0.16 0.09 0.04 0.12;
    0.06 0.55 0.04 0.08 0.02 0.15 0.10;
    0.04 0.06 0.52 0.03 0.18 0.07 0.10;
    0.12 0.38 0.15 0.07 0.05 0.13 0.10
];

Nsource = size(M, 1);

sourceNames = arrayfun( ...
    @(i) sprintf('m%d', i), ...
    (1:Nsource)', ...
    'UniformOutput', false);

%% ========================================================================
% 5. Original BPA Validity Verification
% =========================================================================

fprintf('--- Original BPA Validity ---\n');

validate_bpa_matrix(M, tol);

for i = 1:Nsource

    fprintf('m%d: sum = %.12f, valid\n', ...
        i, sum(M(i, :)));

end

%% ========================================================================
% 6. Prescribed Cluster Configuration
% =========================================================================

% Four prescribed clusters:
%
% C1 = {m1,m2,m3,m4}
% C2 = {m5}
% C3 = {m6}
% C4 = {m7}
%
% The prescribed configuration illustrates intra-cluster
% compression and subsequent inter-cluster fusion.
%
% No adaptive cluster selection is performed here.

clusters = {
    [1 2 3 4]
    5
    6
    7
};

Ncluster = numel(clusters);

c_star = Ncluster;

clusterNames = {
    'C1_Compressed'
    'C2_m5'
    'C3_m6'
    'C4_m7'
};

fprintf('\n--- Prescribed Cluster Configuration ---\n');

for q = 1:Ncluster

    fprintf('C%d = {', q);

    idx = clusters{q};

    for j = 1:numel(idx)

        if j < numel(idx)
            fprintf('m%d, ', idx(j));
        else
            fprintf('m%d', idx(j));
        end

    end

    fprintf('}\n');

end

fprintf('\nOriginal evidence sources : %d\n', Nsource);
fprintf('Compressed evidence sources: %d\n', Ncluster);

compressionRatio = ...
    1 - Ncluster/Nsource;

fprintf('Compression ratio          : %.4f%%\n', ...
    100*compressionRatio);

%% ========================================================================
% 7. Illustrative Feature Reliability and Discriminability
% =========================================================================

% Latest AH-CWEC weighting mechanism:
%
% W_v = (alpha_v + epsilon1)*(Q_tilde_v + epsilon1)
%
% where:
%
%   alpha_v:
%       OOF Balanced Accuracy
%
%   Q_tilde_v:
%       Normalized mutual information
%
% Since this numerical example contains only prescribed BPAs,
% no training dataset is available for actual OOF or MI estimation.
%
% The following indicators are illustrative values constructed
% to reproduce the prescribed local weights of the original example.
%
% They must NOT be interpreted as empirically estimated results.

targetWeightsC1 = [
    0.24
    0.28
    0.21
    0.27
];

assert(abs(sum(targetWeightsC1)-1) < tol, ...
    'Target local weights are not normalized.');

% Prescribed reliability indicators

alpha = [
    0.80
    0.85
    0.75
    0.82
    0.90
    0.88
    0.70
];

% Scaling constant used ONLY to construct illustrative
% indicator values. It is NOT an AH-CWEC hyperparameter.

illustrativeScale = 2.0;

% Construct normalized MI indicators for the first cluster
% so that its original prescribed local weights are preserved.

Q_tilde = zeros(Nsource, 1);

Q_tilde(1:4) = ...
    illustrativeScale * targetWeightsC1 ...
    ./ (alpha(1:4)+epsilon1) ...
    - epsilon1;

% Illustrative normalized MI indicators for singleton clusters.
% Their precise values do not affect singleton compression.
%
% Q_tilde includes both 0 and 1, consistent with global
% min-max normalization of nonconstant discriminability scores.

Q_tilde(5) = 1.00;
Q_tilde(6) = 0.85;
Q_tilde(7) = 0.00;

assert(all(alpha >= 0 & alpha <= 1), ...
    'Reliability indicators must lie in [0,1].');

assert(all(Q_tilde >= 0 & Q_tilde <= 1), ...
    'Normalized MI indicators must lie in [0,1].');

%% ========================================================================
% 8. Joint Feature Weight Calculation
% =========================================================================

% Eq. (feature_weight):
%
% W_v = (alpha_v + epsilon1)*(Q_tilde_v + epsilon1)

baseWeights = ...
    (alpha + epsilon1) .* ...
    (Q_tilde + epsilon1);

assert(all(isfinite(baseWeights)), ...
    'Non-finite base weights detected.');

assert(all(baseWeights > 0), ...
    'Base weights must be positive.');

globalNormalizedWeights = ...
    baseWeights / sum(baseWeights);

fprintf('\n--- Illustrative Feature Weight Calculation ---\n');

fprintf('%-10s %12s %12s %14s\n', ...
    'Source', 'OOF BA', 'Norm. MI', 'Base weight');

for v = 1:Nsource

    fprintf('%-10s %12.6f %12.6f %14.8f\n', ...
        sourceNames{v}, ...
        alpha(v), ...
        Q_tilde(v), ...
        baseWeights(v));

end

%% ========================================================================
% 9. Intra-Cluster Weighted Soft Compression
% =========================================================================

% Eq. (local_weight):
%
% w_{v,q} = W_v / sum_{u in Cq} W_u
%
% Eq. (weighted_compression):
%
% m_tilde_q(A) = sum_{v in Cq} w_{v,q}*m_v(A)

[Mcluster, localWeights, clusterID, ...
    compressionMatrix] = weighted_soft_compression( ...
        M, clusters, baseWeights, tol);

validate_bpa_matrix(Mcluster, tol);

weightsC1 = localWeights(clusters{1}).';

mComp = Mcluster(1, :);

% Check consistency with the original prescribed weights.

weightConsistencyError = max(abs( ...
    weightsC1(:)-targetWeightsC1(:)));

assert(weightConsistencyError < tol, ...
    'Original prescribed weights were not preserved.');

fprintf('\n--- Locally Normalized Weights ---\n');

for q = 1:Ncluster

    idx = clusters{q};

    fprintf('Cluster C%d:\n', q);

    for j = 1:numel(idx)

        fprintf('  w(m%d,C%d) = %.8f\n', ...
            idx(j), q, localWeights(idx(j)));

    end

    fprintf('  Weight sum = %.12f\n', ...
        sum(localWeights(idx)));

end

fprintf('\nWeight consistency error = %.12e\n', ...
    weightConsistencyError);

fprintf('\n--- Compressed Cluster-Level BPAs ---\n');

for q = 1:Ncluster

    fprintf('\nCluster C%d:\n', q);

    for j = 1:F

        fprintf('%-18s : %.8f\n', ...
            focalNames{j}, Mcluster(q,j));

    end

    fprintf('Mass sum = %.12f\n', ...
        sum(Mcluster(q,:)));

end

%% ========================================================================
% 10. Convex Combination Property
% =========================================================================

% Each mass assigned by the compressed BPA should lie
% within the range of corresponding masses of cluster members.

convexityError = zeros(Ncluster, 1);

for q = 1:Ncluster

    idx = clusters{q};

    lowerBound = min(M(idx,:), [], 1);
    upperBound = max(M(idx,:), [], 1);

    lowerViolation = max( ...
        lowerBound-Mcluster(q,:), 0);

    upperViolation = max( ...
        Mcluster(q,:)-upperBound, 0);

    convexityError(q) = max([ ...
        lowerViolation, upperViolation]);

end

maxConvexityError = max(convexityError);

assert(maxConvexityError < tol, ...
    'Convex combination property failed.');

%% ========================================================================
% 11. Jousselme Similarity Matrix
% =========================================================================

% D(A,B) = |A intersection B| / |A union B|

D = zeros(F, F);

for i = 1:F

    for j = 1:F

        A = logical(focalSets(i,:));
        B = logical(focalSets(j,:));

        intersectionSize = sum(A & B);
        unionSize = sum(A | B);

        if unionSize == 0

            D(i,j) = 1;

        else

            D(i,j) = ...
                intersectionSize/unionSize;

        end

    end

end

D = (D+D')/2;

% Verify positive semidefiniteness numerically.

eigenvaluesD = eig(D);

minimumEigenvalueD = min(eigenvaluesD);

assert(minimumEigenvalueD >= -tol, ...
    'Jousselme matrix is not positive semidefinite.');

fprintf('\n--- Jousselme Similarity Matrix ---\n');

disp(D);

fprintf('Minimum eigenvalue = %.12e\n', ...
    minimumEigenvalueD);

%% ========================================================================
% 12. Deng Entropy Analysis
% =========================================================================

entropyOriginal = zeros(Nsource, 1);

for i = 1:Nsource

    entropyOriginal(i) = ...
        deng_entropy(M(i,:), focalSets);

end

entropyCluster = zeros(Ncluster, 1);

for q = 1:Ncluster

    entropyCluster(q) = ...
        deng_entropy(Mcluster(q,:), focalSets);

end

% The analysis focuses on C1 because C2-C4 are singletons.

idxC1 = clusters{1};

entropyBefore = ...
    weightsC1 * entropyOriginal(idxC1);

entropyAfter = entropyCluster(1);

entropyChange = ...
    entropyAfter-entropyBefore;

fprintf('\n--- Deng Entropy Analysis ---\n');

for i = 1:numel(idxC1)

    fprintf('E_D(m%d) = %.8f bits\n', ...
        idxC1(i), entropyOriginal(idxC1(i)));

end

fprintf('\n');

fprintf('Weighted entropy before = %.8f bits\n', ...
    entropyBefore);

fprintf('Entropy after compression = %.8f bits\n', ...
    entropyAfter);

fprintf('Entropy change = %.8f bits\n', ...
    entropyChange);

% Deng entropy is concave in the BPA.
% Therefore, entropy of a convex combination is no smaller
% than the weighted average entropy of the constituents.

assert(entropyChange >= -tol, ...
    'Deng entropy concavity verification failed.');

%% ========================================================================
% 13. Intra-Cluster Jousselme Distance
% =========================================================================

Nc1 = numel(idxC1);

distanceToCompressed = zeros(Nc1, 1);

for i = 1:Nc1

    distanceToCompressed(i) = ...
        jousselme_distance( ...
            M(idxC1(i),:), mComp, D);

end

weightedMeanDistance = ...
    weightsC1 * distanceToCompressed;

weightedSquaredDistance = ...
    weightsC1 * (distanceToCompressed.^2);

fprintf('\n--- Intra-Cluster Jousselme Distances ---\n');

for i = 1:Nc1

    fprintf('d_J(m%d,mComp) = %.8f\n', ...
        idxC1(i), distanceToCompressed(i));

end

fprintf('\nWeighted mean distance = %.8f\n', ...
    weightedMeanDistance);

fprintf('Weighted squared distance = %.12f\n', ...
    weightedSquaredDistance);

%% ========================================================================
% 14. Pairwise Jousselme Distances
% =========================================================================

pairwiseDistance = zeros(Nsource, Nsource);

for i = 1:Nsource

    for j = i:Nsource

        dij = jousselme_distance( ...
            M(i,:), M(j,:), D);

        pairwiseDistance(i,j) = dij;
        pairwiseDistance(j,i) = dij;

    end

end

pairwiseC1 = ...
    pairwiseDistance(idxC1, idxC1);

%% ========================================================================
% 15. Weighted Pairwise Distance Identity
% =========================================================================

% sum_i w_i*d_J^2(m_i,mComp)
%
% = 1/2 * sum_i sum_j w_i*w_j*d_J^2(m_i,m_j)

pairwiseWeightedSquared = 0;

for i = 1:Nc1

    for j = 1:Nc1

        pairwiseWeightedSquared = ...
            pairwiseWeightedSquared + ...
            0.5 * ...
            weightsC1(i) * ...
            weightsC1(j) * ...
            pairwiseC1(i,j)^2;

    end

end

identityError = abs( ...
    weightedSquaredDistance- ...
    pairwiseWeightedSquared);

fprintf('\n--- Weighted Pairwise Distance Identity ---\n');

fprintf('Weighted squared distance : %.12f\n', ...
    weightedSquaredDistance);

fprintf('Pairwise identity value   : %.12f\n', ...
    pairwiseWeightedSquared);

fprintf('Absolute identity error   : %.12e\n', ...
    identityError);

%% ========================================================================
% 16. Proposition 1:
% Weighted Jousselme-Distance Minimization
% =========================================================================

% Objective function:
%
% J(m) = sum_i w_i*d_J^2(m,m_i)
%
% Weighted barycenter:
%
% mComp = sum_i w_i*m_i
%
% The numerical example illustrates Proposition 1.
% Global optimality follows from the analytical proof,
% not merely from comparison with finitely many candidates.

candidateNames = {
    'Compressed_BPA'
    'Original_m1'
    'Original_m2'
    'Original_m3'
    'Original_m4'
    'Uniform_BPA'
    'Unweighted_Mean'
};

candidateBPAs = [
    mComp;
    M(idxC1,:);
    ones(1,F)/F;
    mean(M(idxC1,:),1)
];

validate_bpa_matrix(candidateBPAs, tol);

Ncandidates = size(candidateBPAs,1);

objectiveValues = zeros(Ncandidates,1);

for k = 1:Ncandidates

    candidate = candidateBPAs(k,:);

    objectiveValues(k) = ...
        weighted_distance_objective( ...
            candidate, ...
            M(idxC1,:), ...
            weightsC1, ...
            D);

end

[minimumObjective, bestCandidateIndex] = ...
    min(objectiveValues);

optimalityError = abs( ...
    objectiveValues(1)-minimumObjective);

fprintf('\n--- Weighted Jousselme Objective ---\n');

for k = 1:Ncandidates

    fprintf('%-22s : %.12f\n', ...
        candidateNames{k}, objectiveValues(k));

end

fprintf('\nMinimum among tested candidates: %s\n', ...
    candidateNames{bestCandidateIndex});

fprintf('Minimum objective value = %.12f\n', ...
    minimumObjective);

fprintf('Numerical optimality error = %.12e\n', ...
    optimalityError);

%% ========================================================================
% 17. Weighted Barycenter Identity
% =========================================================================

% J(m) = J(mComp) + d_J^2(mComp,m)

barycenterIdentityErrors = zeros(Ncandidates,1);

objectiveGap = zeros(Ncandidates,1);

distanceFromBarycenterSquared = zeros(Ncandidates,1);

for k = 1:Ncandidates

    candidate = candidateBPAs(k,:);

    distanceFromBarycenterSquared(k) = ...
        jousselme_distance( ...
            mComp, candidate, D)^2;

    predictedObjective = ...
        objectiveValues(1) + ...
        distanceFromBarycenterSquared(k);

    objectiveGap(k) = ...
        objectiveValues(k)-objectiveValues(1);

    barycenterIdentityErrors(k) = abs( ...
        objectiveValues(k)-predictedObjective);

end

maxBarycenterError = ...
    max(barycenterIdentityErrors);

fprintf('\n--- Weighted Barycenter Identity ---\n');

fprintf('Maximum identity error = %.12e\n', ...
    maxBarycenterError);

%% ========================================================================
% 18. Full Dempster Fusion
% =========================================================================

fprintf('\n--- Full D-S Fusion ---\n');

[mFull, conflictFull] = ...
    fuse_bpa_matrix(M, focalSets);

validate_bpa_matrix(mFull, tol);

fprintf('Number of evidence sources = %d\n', ...
    Nsource);

fprintf('Number of combination operations = %d\n', ...
    Nsource-1);

for j = 1:F

    fprintf('%-18s : %.8f\n', ...
        focalNames{j}, mFull(j));

end

%% ========================================================================
% 19. AH-CWEC Inter-Cluster Fusion
% =========================================================================

fprintf('\n--- AH-CWEC Inter-Cluster Fusion ---\n');

[mAHCWEC, conflictAHCWEC] = ...
    fuse_bpa_matrix(Mcluster, focalSets);

validate_bpa_matrix(mAHCWEC, tol);

fprintf('Number of cluster-level sources = %d\n', ...
    Ncluster);

fprintf('Number of combination operations = %d\n', ...
    Ncluster-1);

for j = 1:F

    fprintf('%-18s : %.8f\n', ...
        focalNames{j}, mAHCWEC(j));

end

% Reduction in the number of combination operations.

combinationReduction = ...
    1-(Ncluster-1)/(Nsource-1);

fprintf('\nCombination operation reduction = %.4f%%\n', ...
    100*combinationReduction);

%% ========================================================================
% 20. Global Belief Comparison
% =========================================================================

globalJousselme = jousselme_distance( ...
    mFull, mAHCWEC, D);

entropyFull = ...
    deng_entropy(mFull, focalSets);

entropyAHCWEC = ...
    deng_entropy(mAHCWEC, focalSets);

globalEntropyChange = ...
    entropyAHCWEC-entropyFull;

massDifference = ...
    mAHCWEC-mFull;

fprintf('\n--- Global Belief Comparison ---\n');

fprintf('Jousselme distance       = %.8f\n', ...
    globalJousselme);

fprintf('Full D-S Deng entropy    = %.8f bits\n', ...
    entropyFull);

fprintf('AH-CWEC Deng entropy     = %.8f bits\n', ...
    entropyAHCWEC);

fprintf('Entropy difference       = %.8f bits\n', ...
    globalEntropyChange);

fprintf('\n%-18s %12s %12s %12s\n', ...
    'Focal element', ...
    'Full D-S', ...
    'AH-CWEC', ...
    'Difference');

for j = 1:F

    fprintf('%-18s %12.8f %12.8f %12.8f\n', ...
        focalNames{j}, ...
        mFull(j), ...
        mAHCWEC(j), ...
        massDifference(j));

end

%% ========================================================================
% 21. Pignistic Probability Transformation
% =========================================================================

BetPFull = pignistic_transform( ...
    mFull, focalSets, K);

BetPAHCWEC = pignistic_transform( ...
    mAHCWEC, focalSets, K);

[confidenceFull, decisionFull] = ...
    max(BetPFull);

[confidenceAHCWEC, decisionAHCWEC] = ...
    max(BetPAHCWEC);

BetPDifference = ...
    BetPAHCWEC-BetPFull;

fprintf('\n--- Final Pignistic Probabilities ---\n');

fprintf('%-15s %12s %12s %12s\n', ...
    'Class', 'Full D-S', 'AH-CWEC', 'Difference');

for k = 1:K

    fprintf('theta%-10d %12.8f %12.8f %12.8f\n', ...
        k, ...
        BetPFull(k), ...
        BetPAHCWEC(k), ...
        BetPDifference(k));

end

fprintf('\nFull D-S decision : theta%d\n', ...
    decisionFull);

fprintf('AH-CWEC decision  : theta%d\n', ...
    decisionAHCWEC);

fprintf('Full D-S maximum BetP : %.8f\n', ...
    confidenceFull);

fprintf('AH-CWEC maximum BetP  : %.8f\n', ...
    confidenceAHCWEC);

%% ========================================================================
% 22. Boundary Consistency Verification
% =========================================================================

% When c = Nsource, every cluster is a singleton.
%
% The actual weighted soft compression mechanism is executed.
% This verifies:
%
%   1. Local weights are all equal to one.
%   2. Cluster BPAs equal the original BPAs.
%   3. Final fusion equals Full D-S.
%   4. Pignistic probabilities remain identical.

boundaryClusters = ...
    num2cell((1:Nsource)');

[Mboundary, boundaryWeights, ...
    boundaryClusterID, boundaryCompressionMatrix] = ...
    weighted_soft_compression( ...
        M, boundaryClusters, baseWeights, tol);

[mBoundary, ~] = ...
    fuse_bpa_matrix(Mboundary, focalSets);

BetPBoundary = ...
    pignistic_transform( ...
        mBoundary, focalSets, K);

boundaryWeightError = ...
    max(abs(boundaryWeights-1));

boundaryBPAError = ...
    max(abs(Mboundary(:)-M(:)));

boundaryError = ...
    max(abs(mBoundary-mFull));

boundaryBetPError = ...
    max(abs(BetPBoundary-BetPFull));

fprintf('\n--- Boundary Consistency Verification ---\n');

fprintf('Local weight error = %.12e\n', ...
    boundaryWeightError);

fprintf('Cluster BPA error  = %.12e\n', ...
    boundaryBPAError);

fprintf('Final fusion error = %.12e\n', ...
    boundaryError);

fprintf('Final BetP error   = %.12e\n', ...
    boundaryBetPError);

%% ========================================================================
% 23. Final Numerical Verification
% =========================================================================

assert(weightConsistencyError < 1e-9, ...
    'Prescribed weight consistency failed.');

assert(maxConvexityError < 1e-9, ...
    'Convex combination property failed.');

assert(identityError < 1e-9, ...
    'Weighted pairwise distance identity failed.');

assert(maxBarycenterError < 1e-9, ...
    'Weighted barycenter identity failed.');

assert(optimalityError < 1e-9, ...
    'Numerical objective comparison failed.');

assert(boundaryWeightError < 1e-9, ...
    'Boundary local weight consistency failed.');

assert(boundaryBPAError < 1e-9, ...
    'Boundary BPA consistency failed.');

assert(boundaryError < 1e-9, ...
    'Boundary fusion consistency failed.');

assert(boundaryBetPError < 1e-9, ...
    'Boundary BetP consistency failed.');

assert(abs(sum(mFull)-1) < tol, ...
    'Full D-S fusion is not normalized.');

assert(abs(sum(mAHCWEC)-1) < tol, ...
    'AH-CWEC fusion is not normalized.');

assert(abs(sum(BetPFull)-1) < tol, ...
    'Full D-S BetP is not normalized.');

assert(abs(sum(BetPAHCWEC)-1) < tol, ...
    'AH-CWEC BetP is not normalized.');

%% ========================================================================
% 24. Export Excel Results
% =========================================================================

fprintf('\n--- Exporting Excel Results ---\n');

if exist(outputFile, 'file')

    delete(outputFile);

end

%% ------------------------------------------------------------------------
% Sheet 1: Original_BPAs
% -------------------------------------------------------------------------

T1 = array2table( ...
    M, ...
    'VariableNames', focalNames);

T1 = addvars( ...
    T1, sourceNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Evidence');

writetable( ...
    T1, outputFile, ...
    'Sheet', 'Original_BPAs');

%% ------------------------------------------------------------------------
% Sheet 2: Feature_Weights
% -------------------------------------------------------------------------

T2 = table( ...
    sourceNames, ...
    alpha, ...
    Q_tilde, ...
    baseWeights, ...
    globalNormalizedWeights, ...
    clusterID, ...
    localWeights, ...
    'VariableNames', { ...
    'Evidence', ...
    'Illustrative_OOF_BA', ...
    'Illustrative_Normalized_MI', ...
    'Base_Weight', ...
    'Global_Normalized_Weight', ...
    'Cluster_ID', ...
    'Local_Weight'});

writetable( ...
    T2, outputFile, ...
    'Sheet', 'Feature_Weights');

%% ------------------------------------------------------------------------
% Sheet 3: Cluster_BPAs
% -------------------------------------------------------------------------

T3 = array2table( ...
    Mcluster, ...
    'VariableNames', focalNames);

T3 = addvars( ...
    T3, clusterNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Cluster');

writetable( ...
    T3, outputFile, ...
    'Sheet', 'Cluster_BPAs');

%% ------------------------------------------------------------------------
% Sheet 4: Cluster_Mapping
% -------------------------------------------------------------------------

T4 = table( ...
    sourceNames, ...
    clusterID, ...
    localWeights, ...
    'VariableNames', { ...
    'Evidence', ...
    'Cluster_ID', ...
    'Local_Weight'});

writetable( ...
    T4, outputFile, ...
    'Sheet', 'Cluster_Mapping');

%% ------------------------------------------------------------------------
% Sheet 5: Compression_Matrix
% -------------------------------------------------------------------------

T5 = array2table( ...
    compressionMatrix, ...
    'VariableNames', sourceNames);

T5 = addvars( ...
    T5, clusterNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Cluster');

writetable( ...
    T5, outputFile, ...
    'Sheet', 'Compression_Matrix');

%% ------------------------------------------------------------------------
% Sheet 6: Deng_Entropy
% -------------------------------------------------------------------------

entropyNames = [
    sourceNames;
    clusterNames
];

entropyValues = [
    entropyOriginal;
    entropyCluster
];

T6 = table( ...
    entropyNames, ...
    entropyValues, ...
    'VariableNames', { ...
    'Evidence', ...
    'Deng_Entropy_bits'});

writetable( ...
    T6, outputFile, ...
    'Sheet', 'Deng_Entropy');

%% ------------------------------------------------------------------------
% Sheet 7: IntraCluster_Distance
% -------------------------------------------------------------------------

T7 = table( ...
    sourceNames(idxC1), ...
    weightsC1(:), ...
    entropyOriginal(idxC1), ...
    distanceToCompressed, ...
    distanceToCompressed.^2, ...
    weightsC1(:).*distanceToCompressed.^2, ...
    'VariableNames', { ...
    'Evidence', ...
    'Local_Weight', ...
    'Deng_Entropy', ...
    'Jousselme_Distance', ...
    'Squared_Jousselme_Distance', ...
    'Weighted_Squared_Distance'});

writetable( ...
    T7, outputFile, ...
    'Sheet', 'IntraCluster_Distance');

%% ------------------------------------------------------------------------
% Sheet 8: Pairwise_Jousselme
% -------------------------------------------------------------------------

T8 = array2table( ...
    pairwiseDistance, ...
    'VariableNames', sourceNames);

T8 = addvars( ...
    T8, sourceNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Evidence');

writetable( ...
    T8, outputFile, ...
    'Sheet', 'Pairwise_Jousselme');

%% ------------------------------------------------------------------------
% Sheet 9: Jousselme_Matrix
% -------------------------------------------------------------------------

T9 = array2table( ...
    D, ...
    'VariableNames', focalNames);

T9 = addvars( ...
    T9, focalNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Focal_Element');

writetable( ...
    T9, outputFile, ...
    'Sheet', 'Jousselme_Matrix');

%% ------------------------------------------------------------------------
% Sheet 10: Geometric_Optimality
% -------------------------------------------------------------------------

T10 = table( ...
    candidateNames, ...
    objectiveValues, ...
    objectiveGap, ...
    distanceFromBarycenterSquared, ...
    barycenterIdentityErrors, ...
    'VariableNames', { ...
    'Candidate_BPA', ...
    'Weighted_Squared_Distance', ...
    'Objective_Gap', ...
    'Squared_Distance_From_Barycenter', ...
    'Identity_Error'});

writetable( ...
    T10, outputFile, ...
    'Sheet', 'Geometric_Optimality');

%% ------------------------------------------------------------------------
% Sheet 11: Candidate_BPAs
% -------------------------------------------------------------------------

T11 = array2table( ...
    candidateBPAs, ...
    'VariableNames', focalNames);

T11 = addvars( ...
    T11, candidateNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Candidate');

writetable( ...
    T11, outputFile, ...
    'Sheet', 'Candidate_BPAs');

%% ------------------------------------------------------------------------
% Sheet 12: Final_Fusion_BPAs
% -------------------------------------------------------------------------

finalFusionNames = {
    'Full_DS'
    'AH_CWEC'
};

finalMasses = [
    mFull;
    mAHCWEC
];

T12 = array2table( ...
    finalMasses, ...
    'VariableNames', focalNames);

T12 = addvars( ...
    T12, finalFusionNames, ...
    'Before', 1, ...
    'NewVariableNames', 'Method');

writetable( ...
    T12, outputFile, ...
    'Sheet', 'Final_Fusion_BPAs');

%% ------------------------------------------------------------------------
% Sheet 13: BetP_Comparison
% -------------------------------------------------------------------------

T13 = table( ...
    finalFusionNames, ...
    [BetPFull(1); BetPAHCWEC(1)], ...
    [BetPFull(2); BetPAHCWEC(2)], ...
    [BetPFull(3); BetPAHCWEC(3)], ...
    [confidenceFull; confidenceAHCWEC], ...
    {sprintf('theta%d',decisionFull); ...
     sprintf('theta%d',decisionAHCWEC)}, ...
    'VariableNames', { ...
    'Method', ...
    'BetP_theta1', ...
    'BetP_theta2', ...
    'BetP_theta3', ...
    'Maximum_BetP', ...
    'Decision'});

writetable( ...
    T13, outputFile, ...
    'Sheet', 'BetP_Comparison');

%% ------------------------------------------------------------------------
% Sheet 14: Fusion_Conflict
% -------------------------------------------------------------------------

conflictMethod = [
    repmat({'Full_DS'},numel(conflictFull),1);
    repmat({'AH_CWEC'},numel(conflictAHCWEC),1)
];

conflictStep = [
    (1:numel(conflictFull))';
    (1:numel(conflictAHCWEC))'
];

conflictValue = [
    conflictFull(:);
    conflictAHCWEC(:)
];

T14 = table( ...
    conflictMethod, ...
    conflictStep, ...
    conflictValue, ...
    'VariableNames', { ...
    'Method', ...
    'Combination_Step', ...
    'Conflict_Mass'});

writetable( ...
    T14, outputFile, ...
    'Sheet', 'Fusion_Conflict');

%% ------------------------------------------------------------------------
% Sheet 15: Boundary_Consistency
% -------------------------------------------------------------------------

boundaryMetricNames = {
    'Local_Weight_Error'
    'Cluster_BPA_Error'
    'Final_Fusion_Error'
    'Pignistic_Probability_Error'
};

boundaryMetricValues = [
    boundaryWeightError
    boundaryBPAError
    boundaryError
    boundaryBetPError
];

T15 = table( ...
    boundaryMetricNames, ...
    boundaryMetricValues, ...
    'VariableNames', { ...
    'Metric', ...
    'Value'});

writetable( ...
    T15, outputFile, ...
    'Sheet', 'Boundary_Consistency');

%% ------------------------------------------------------------------------
% Sheet 16: Summary_Metrics
% -------------------------------------------------------------------------

metricNames = {
    'Original_Evidence_Sources'
    'Selected_Clusters'
    'Compression_Ratio_Percent'
    'Full_DS_Combination_Operations'
    'AH_CWEC_Combination_Operations'
    'Combination_Reduction_Percent'
    'Weight_Consistency_Error'
    'Maximum_Convexity_Error'
    'Weighted_Deng_Entropy_Before'
    'Deng_Entropy_After'
    'Deng_Entropy_Change'
    'Weighted_Mean_Jousselme'
    'Weighted_Squared_Jousselme'
    'Pairwise_Squared_Identity'
    'Pairwise_Identity_Error'
    'Geometric_Optimality_Error'
    'Maximum_Barycenter_Identity_Error'
    'Minimum_Jousselme_Matrix_Eigenvalue'
    'Global_Jousselme_Distance'
    'Full_DS_Deng_Entropy'
    'AH_CWEC_Deng_Entropy'
    'Global_Entropy_Change'
    'Full_DS_Maximum_BetP'
    'AH_CWEC_Maximum_BetP'
    'Boundary_Consistency_Error'
};

metricValues = [
    Nsource
    Ncluster
    100*compressionRatio
    Nsource-1
    Ncluster-1
    100*combinationReduction
    weightConsistencyError
    maxConvexityError
    entropyBefore
    entropyAfter
    entropyChange
    weightedMeanDistance
    weightedSquaredDistance
    pairwiseWeightedSquared
    identityError
    optimalityError
    maxBarycenterError
    minimumEigenvalueD
    globalJousselme
    entropyFull
    entropyAHCWEC
    globalEntropyChange
    confidenceFull
    confidenceAHCWEC
    boundaryError
];

T16 = table( ...
    metricNames, ...
    metricValues, ...
    'VariableNames', { ...
    'Metric', ...
    'Value'});

writetable( ...
    T16, outputFile, ...
    'Sheet', 'Summary_Metrics');

%% ------------------------------------------------------------------------
% Sheet 17: Experiment_Config
% -------------------------------------------------------------------------

settingNames = {
    'Experiment'
    'Number_of_Classes'
    'Number_of_Original_Sources'
    'Number_of_Clusters'
    'Weighting_Mechanism'
    'Feature_Indicators'
    'Weight_Epsilon'
    'Cluster_Configuration'
    'Compression_Method'
    'Fusion_Operator'
    'Decision_Method'
    'Nested_CV'
    'Statistical_Independence'
    'Geometric_Optimality_Scope'
};

settingValues = {
    'Numerical illustration'
    num2str(K)
    num2str(Nsource)
    num2str(Ncluster)
    'OOF Balanced Accuracy + Mutual Information'
    'Prescribed illustrative values, not empirical estimates'
    num2str(epsilon1)
    'Prescribed four-cluster configuration'
    'Locally normalized weighted convex aggregation'
    'Dempster combination'
    'Pignistic probability transformation'
    'Not evaluated in this numerical example'
    'Not established by compression'
    'Weighted squared Jousselme-distance minimization'
};

T17 = table( ...
    settingNames, ...
    settingValues, ...
    'VariableNames', { ...
    'Setting', ...
    'Value'});

writetable( ...
    T17, outputFile, ...
    'Sheet', 'Experiment_Config');

%% ========================================================================
% 25. Final Console Summary
% =========================================================================

fprintf('\n');
fprintf('=========================================================\n');
fprintf('          NUMERICAL VALIDATION SUMMARY\n');
fprintf('=========================================================\n');

fprintf('Original evidence sources : %d\n', ...
    Nsource);

fprintf('Prescribed clusters       : %d\n', ...
    Ncluster);

fprintf('Evidence compression      : %.4f%%\n', ...
    100*compressionRatio);

fprintf('Combination reduction     : %.4f%%\n', ...
    100*combinationReduction);

fprintf('\nBelief preservation within C1:\n');

fprintf('Weighted Deng entropy before : %.8f\n', ...
    entropyBefore);

fprintf('Deng entropy after           : %.8f\n', ...
    entropyAfter);

fprintf('Entropy change               : %.8f\n', ...
    entropyChange);

fprintf('Weighted Jousselme distance  : %.8f\n', ...
    weightedMeanDistance);

fprintf('Weighted squared distance    : %.12f\n', ...
    weightedSquaredDistance);

fprintf('\nGeometric verification:\n');

fprintf('Pairwise identity error   : %.12e\n', ...
    identityError);

fprintf('Barycenter identity error : %.12e\n', ...
    maxBarycenterError);

fprintf('\nFinal fusion comparison:\n');

fprintf('Global Jousselme distance : %.8f\n', ...
    globalJousselme);

fprintf('Full D-S decision         : theta%d\n', ...
    decisionFull);

fprintf('AH-CWEC decision          : theta%d\n', ...
    decisionAHCWEC);

fprintf('\nBoundary consistency error: %.12e\n', ...
    boundaryError);

fprintf('\nAll numerical verification tests passed.\n');

fprintf('\nExcel workbook:\n%s\n', outputFile);

fprintf('\nNOTE:\n');

fprintf(['This example uses prescribed clusters and illustrative ' ...
    'feature indicators.\n']);

fprintf(['It validates the compression and fusion operations, ' ...
    'not nested-CV selection.\n']);

fprintf(['It does not establish statistical independence ' ...
    'or improved predictive performance.\n']);

fprintf('=========================================================\n');

end

%% ========================================================================
% Local Function 1:
% Weighted Soft Compression
% =========================================================================

function [Mcluster, localWeights, clusterID, W] = ...
    weighted_soft_compression( ...
        M, clusters, baseWeights, tol)

    [Nsource, F] = size(M);

    Ncluster = numel(clusters);

    baseWeights = baseWeights(:);

    assert(numel(baseWeights) == Nsource, ...
        'Base weight dimension mismatch.');

    assert(all(isfinite(baseWeights)), ...
        'Invalid base weights.');

    assert(all(baseWeights > 0), ...
        'Base weights must be positive.');

    localWeights = zeros(Nsource, 1);

    clusterID = zeros(Nsource, 1);

    W = zeros(Ncluster, Nsource);

    memberCount = zeros(Nsource, 1);

    %% Construct the compression matrix.

    for q = 1:Ncluster

        idx = clusters{q}(:);

        assert(~isempty(idx), ...
            'Empty cluster detected.');

        assert(all(idx >= 1 & idx <= Nsource), ...
            'Invalid cluster member index.');

        assert(all(idx == floor(idx)), ...
            'Cluster indices must be integers.');

        memberCount(idx) = memberCount(idx)+1;

        w = baseWeights(idx);

        w = w/sum(w);

        localWeights(idx) = w;

        clusterID(idx) = q;

        W(q,idx) = w.';

    end

    %% Verify the partition.

    assert(all(memberCount == 1), ...
        'Clusters must form a disjoint and complete partition.');

    assert(all(abs(sum(W,2)-1) < tol), ...
        'Cluster weights are not normalized.');

    %% Weighted convex aggregation.

    Mcluster = W*M;

    %% Numerical safeguard.

    for q = 1:Ncluster

        mq = Mcluster(q,:);

        mq = max(mq,0);

        s = sum(mq);

        assert(isfinite(s) && s > tol, ...
            'Invalid compressed BPA.');

        Mcluster(q,:) = mq/s;

    end

    assert(isequal(size(Mcluster),[Ncluster,F]), ...
        'Compressed BPA dimension mismatch.');

    validate_bpa_matrix(Mcluster,tol);

end

%% ========================================================================
% Local Function 2:
% BPA Validity Verification
% =========================================================================

function validate_bpa_matrix(M,tol)

    assert(~isempty(M), ...
        'Empty BPA matrix.');

    assert(all(isfinite(M(:))), ...
        'Non-finite BPA values detected.');

    assert(all(M(:) >= -tol), ...
        'Negative mass detected.');

    massSum = sum(M,2);

    assert(all(abs(massSum-1) < tol), ...
        'BPA normalization failed.');

end

%% ========================================================================
% Local Function 3:
% Deng Entropy
% =========================================================================

function E = deng_entropy(m,focalSets)

    m = m(:);

    F = numel(m);

    assert(size(focalSets,1) == F, ...
        'Focal element dimension mismatch.');

    cardinalities = sum(focalSets,2);

    valid = m > 0;

    E = -sum( ...
        m(valid).*log2( ...
        m(valid)./ ...
        (2.^cardinalities(valid)-1)));

end

%% ========================================================================
% Local Function 4:
% Jousselme Distance
% =========================================================================

function d = jousselme_distance(m1,m2,D)

    m1 = m1(:);
    m2 = m2(:);

    assert(numel(m1) == numel(m2), ...
        'BPA dimension mismatch.');

    delta = m1-m2;

    distanceSquared = ...
        0.5*(delta'*D*delta);

    assert(distanceSquared >= -1e-10, ...
        'Invalid negative squared Jousselme distance.');

    % Numerical precision safeguard.

    distanceSquared = max(0,distanceSquared);

    d = sqrt(distanceSquared);

end

%% ========================================================================
% Local Function 5:
% Weighted Squared Jousselme Objective
% =========================================================================

function J = weighted_distance_objective( ...
    candidate,M,weights,D)

    weights = weights(:);

    N = size(M,1);

    assert(numel(weights) == N, ...
        'Weight dimension mismatch.');

    J = 0;

    for i = 1:N

        dij = jousselme_distance( ...
            candidate,M(i,:),D);

        J = J+weights(i)*dij^2;

    end

end

%% ========================================================================
% Local Function 6:
% Sequential Evidence Fusion
% =========================================================================

function [mFinal,conflicts] = ...
    fuse_bpa_matrix(M,focalSets)

    Nsource = size(M,1);

    assert(Nsource >= 1, ...
        'No evidence sources available.');

    mFinal = M(1,:);

    conflicts = zeros( ...
        max(Nsource-1,0),1);

    for i = 2:Nsource

        [mFinal,conflicts(i-1)] = ...
            dempster_combine( ...
                mFinal,M(i,:),focalSets);

    end

end

%% ========================================================================
% Local Function 7:
% Dempster Combination Rule
% =========================================================================

function [mOut,conflict] = ...
    dempster_combine(m1,m2,focalSets)

    m1 = m1(:);
    m2 = m2(:);

    F = numel(m1);

    assert(numel(m2) == F, ...
        'BPA dimension mismatch.');

    mOut = zeros(F,1);

    conflict = 0;

    for i = 1:F

        if m1(i) == 0
            continue;
        end

        for j = 1:F

            if m2(j) == 0
                continue;
            end

            contribution = ...
                m1(i)*m2(j);

            intersection = ...
                logical(focalSets(i,:)) & ...
                logical(focalSets(j,:));

            if ~any(intersection)

                conflict = ...
                    conflict+contribution;

            else

                index = find( ...
                    all( ...
                        focalSets == ...
                        double(intersection), ...
                        2), ...
                    1);

                assert(~isempty(index), ...
                    'Intersection focal element not found.');

                mOut(index) = ...
                    mOut(index)+contribution;

            end

        end

    end

    normalization = 1-conflict;

    if normalization <= 1e-12

        error('Total or near-total conflict detected.');

    end

    mOut = mOut/normalization;

    %% Numerical safeguard.

    mOut = max(mOut,0);

    s = sum(mOut);

    assert(isfinite(s) && s > 0, ...
        'Invalid fused BPA.');

    mOut = mOut/s;

    mOut = mOut(:).';

end

%% ========================================================================
% Local Function 8:
% Pignistic Probability Transformation
% =========================================================================

function BetP = pignistic_transform( ...
    m,focalSets,K)

    m = m(:);

    F = numel(m);

    BetP = zeros(1,K);

    for i = 1:F

        cardinality = sum(focalSets(i,:));

        if cardinality == 0
            continue;
        end

        for k = 1:K

            if focalSets(i,k) == 1

                BetP(k) = ...
                    BetP(k)+ ...
                    m(i)/cardinality;

            end

        end

    end

    s = sum(BetP);

    assert(isfinite(s) && s > 0, ...
        'Invalid pignistic probabilities.');

    BetP = BetP/s;

end