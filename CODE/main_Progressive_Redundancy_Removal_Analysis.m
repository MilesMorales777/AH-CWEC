function main_Progressive_Redundancy_Removal_Analysis()
% =========================================================================
% Progressive Redundancy Removal Analysis
%
% AH-CWEC:
% Agglomerative Hierarchical Cluster-Weighted Evidence Compression
% for Evidence Fusion
%
% Based on the numerical example in Section 4.
%
% Objectives:
%   1. Examine progressive removal of redundant evidence.
%   2. Compare progressive removal with weighted soft compression.
%   3. Analyze changes in pignistic probabilities.
%   4. Analyze Deng entropy and Jousselme distance.
%   5. Compare final decisions.
%
% Removal order:
%   m4 -> m3 -> m2
%
% Experimental configurations:
%   1. Full D-S
%   2. Remove m4
%   3. Remove m4,m3
%   4. Remove m4,m3,m2
%   5. AH-CWEC
%
% Weighting:
%   OOF Balanced Accuracy + Mutual Information
%
% IMPORTANT:
%   Feature indicators and clusters are prescribed for illustration.
%   No actual training or nested cross-validation is performed.
%
% Output:
%   All results are saved directly to the parent directory
%   of this MATLAB file.
%
%   Existing files with identical names are overwritten.
%   No additional output folder is created.
%
% Required toolbox:
%   None.
% =========================================================================

clc;
close all;

fprintf('\n');
fprintf('=========================================================\n');
fprintf('      Progressive Redundancy Removal Analysis\n');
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

if isempty(parentDir)
    parentDir = codeDir;
end

% Save directly to the parent directory.
% Do not create a new folder.

outputDir = parentDir;

excelFile = fullfile( ...
    outputDir, ...
    'Progressive_Removal_Results.xlsx');

figurePNG = fullfile( ...
    outputDir, ...
    'Progressive_Removal_BetP.png');

figurePDF = fullfile( ...
    outputDir, ...
    'Progressive_Removal_BetP.pdf');

fprintf('Code directory:\n%s\n\n', codeDir);
fprintf('Output directory:\n%s\n\n', outputDir);

%% ========================================================================
% 2. Global Configuration
% =========================================================================

tol = 1e-10;

epsilon1 = 1e-6;

%% ========================================================================
% 3. Frame of Discernment
% =========================================================================

% Theta = {theta1, theta2, theta3}
%
% Focal-element order:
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

F = size(focalSets,1);

%% ========================================================================
% 4. Original Seven BPAs
% =========================================================================

% Identical to the numerical example in main_numerical.m.

M = [
    0.42 0.12 0.05 0.15 0.10 0.03 0.13;
    0.45 0.10 0.04 0.13 0.12 0.04 0.12;
    0.40 0.14 0.06 0.14 0.08 0.05 0.13;
    0.43 0.11 0.05 0.16 0.09 0.04 0.12;
    0.06 0.55 0.04 0.08 0.02 0.15 0.10;
    0.04 0.06 0.52 0.03 0.18 0.07 0.10;
    0.12 0.38 0.15 0.07 0.05 0.13 0.10
];

Nsource = size(M,1);

sourceNames = {
    'm1'
    'm2'
    'm3'
    'm4'
    'm5'
    'm6'
    'm7'
};

%% ========================================================================
% 5. Original BPA Validation
% =========================================================================

fprintf('--- Original BPA Validation ---\n');

validate_bpa_matrix(M,tol);

for i = 1:Nsource

    fprintf('m%d: sum = %.12f, valid\n', ...
        i,sum(M(i,:)));

end

%% ========================================================================
% 6. Prescribed Cluster Configuration
% =========================================================================

% C1 = {m1,m2,m3,m4}
% C2 = {m5}
% C3 = {m6}
% C4 = {m7}

clusters = {
    [1 2 3 4]
    5
    6
    7
};

Ncluster = numel(clusters);

clusterNames = {
    'C1_Compressed'
    'C2_m5'
    'C3_m6'
    'C4_m7'
};

fprintf('\n--- Prescribed Cluster Configuration ---\n');

for q = 1:Ncluster

    fprintf('C%d: ',q);

    fprintf('m%d ',clusters{q});

    fprintf('\n');

end

%% ========================================================================
% 7. Latest AH-CWEC Weighting Mechanism
% =========================================================================

% W_v = (alpha_v + epsilon1)*(Q_tilde_v + epsilon1)
%
% alpha_v:
%   OOF balanced accuracy.
%
% Q_tilde_v:
%   Normalized mutual information.
%
% The numerical example does not contain training samples.
% Therefore, the following indicators are prescribed solely
% for illustrating the joint weighting formula.
%
% They are identical to the indicators in main_numerical.m.
%
% They are NOT empirical estimates.

targetWeightsC1 = [
    0.24
    0.28
    0.21
    0.27
];

alpha = [
    0.80
    0.85
    0.75
    0.82
    0.90
    0.88
    0.70
];

% Used only to reproduce the original illustrative weights.
% This is not an AH-CWEC hyperparameter.

illustrativeScale = 2.0;

Q_tilde = zeros(Nsource,1);

Q_tilde(1:4) = ...
    illustrativeScale*targetWeightsC1 ...
    ./ (alpha(1:4)+epsilon1) ...
    - epsilon1;

Q_tilde(5) = 1.00;
Q_tilde(6) = 0.85;
Q_tilde(7) = 0.00;

assert(all(alpha >= 0 & alpha <= 1), ...
    'Reliability indicators must lie in [0,1].');

assert(all(Q_tilde >= 0 & Q_tilde <= 1), ...
    'Normalized MI indicators must lie in [0,1].');

%% Joint feature weights

baseWeights = ...
    (alpha+epsilon1).* ...
    (Q_tilde+epsilon1);

assert(all(isfinite(baseWeights)), ...
    'Non-finite feature weights detected.');

assert(all(baseWeights > 0), ...
    'Feature weights must be positive.');

fprintf('\n--- Illustrative Feature Weights ---\n');

fprintf('%-8s %12s %12s %14s\n', ...
    'Source','OOF BA','Norm. MI','Base weight');

for v = 1:Nsource

    fprintf('%-8s %12.6f %12.6f %14.8f\n', ...
        sourceNames{v}, ...
        alpha(v), ...
        Q_tilde(v), ...
        baseWeights(v));

end

%% ========================================================================
% 8. Intra-Cluster Weighted Soft Compression
% =========================================================================

% Local weight normalization:
%
% w_{v,q} = W_v / sum_{u in Cq} W_u
%
% Weighted soft compression:
%
% m_q(A) = sum_{v in Cq} w_{v,q}*m_v(A)

[Mcluster,localWeights,clusterID,W] = ...
    weighted_soft_compression( ...
        M,clusters,baseWeights,tol);

validate_bpa_matrix(Mcluster,tol);

weightsC1 = localWeights(clusters{1}).';

mComp = Mcluster(1,:);

weightConsistencyError = max(abs( ...
    weightsC1(:)-targetWeightsC1(:)));

assert(weightConsistencyError < tol, ...
    'Inconsistency with main_numerical.m weights.');

% Verify that singleton clusters remain unchanged.

singletonError = max(abs( ...
    reshape(Mcluster(2:4,:)-M(5:7,:),[],1)));

assert(singletonError < tol, ...
    'Singleton cluster consistency failed.');

fprintf('\n--- Locally Normalized Weights ---\n');

for q = 1:Ncluster

    idx = clusters{q};

    fprintf('Cluster C%d:\n',q);

    for j = 1:numel(idx)

        fprintf('  w(m%d,C%d) = %.8f\n', ...
            idx(j),q,localWeights(idx(j)));

    end

    fprintf('  Sum = %.12f\n', ...
        sum(localWeights(idx)));

end

fprintf('\n--- AH-CWEC Compressed BPA ---\n');

for j = 1:F

    fprintf('%-18s : %.8f\n', ...
        focalNames{j},mComp(j));

end

fprintf('Mass sum = %.12f\n',sum(mComp));

%% ========================================================================
% 9. Progressive Removal Configurations
% =========================================================================

% Every removal configuration starts from the original BPAs.
%
% No mass redistribution is performed after removing a source.
%
% Removal sequence:
%
% Full D-S -> Remove m4 -> Remove m3 -> Remove m2

stageNames = {
    'Full D-S'
    'Remove m4'
    'Remove m4,m3'
    'Remove m4,m3,m2'
    'AH-CWEC'
};

stageLabels = {
    'Full D-S'
    'Remove m_4'
    'Remove m_4,m_3'
    'Remove m_4,m_3,m_2'
    'AH-CWEC'
};

stageSources = {
    [1 2 3 4 5 6 7]
    [1 2 3 5 6 7]
    [1 2 5 6 7]
    [1 5 6 7]
};

Nremoval = numel(stageSources);

Nmethod = Nremoval+1;

% Original sources or reconstructed sources participating
% in the final Dempster combination.

evidenceCounts = [
    7
    6
    5
    4
    4
];

removedCounts = [
    0
    1
    2
    3
];

combinationCounts = evidenceCounts-1;

% All seven original sources contribute to AH-CWEC.
% Four reconstructed sources participate in final fusion.

originalContributionCounts = [
    7
    6
    5
    4
    7
];

%% Result containers

finalMasses = zeros(Nmethod,F);

BetP = zeros(Nmethod,K);

entropyValues = zeros(Nmethod,1);

decisionIndices = zeros(Nmethod,1);

maximumBetP = zeros(Nmethod,1);

%% ========================================================================
% 10. Progressive Dempster Fusion
% =========================================================================

fprintf('\n');
fprintf('=========================================================\n');
fprintf('           Progressive Removal Fusion\n');
fprintf('=========================================================\n');

for s = 1:Nremoval

    indices = stageSources{s};

    % Fuse the retained evidence sources.

    mFused = fuse_bpa_matrix( ...
        M(indices,:),focalSets);

    finalMasses(s,:) = mFused;

    % Pignistic probability transformation.

    BetP(s,:) = pignistic_transform( ...
        mFused,focalSets,K);

    % Deng entropy.

    entropyValues(s) = deng_entropy( ...
        mFused,focalSets);

    % Final decision.

    [maximumBetP(s),decisionIndices(s)] = ...
        max(BetP(s,:));

    %% Console results

    fprintf('\n-----------------------------------------\n');
    fprintf('Stage %d: %s\n',s,stageNames{s});
    fprintf('-----------------------------------------\n');

    fprintf('Retained sources: ');

    fprintf('m%d ',indices);

    fprintf('\n');

    fprintf('Number of sources: %d\n', ...
        numel(indices));

    fprintf('Combination operations: %d\n', ...
        combinationCounts(s));

    for k = 1:K

        fprintf('BetP(theta%d) = %.10f\n', ...
            k,BetP(s,k));

    end

    fprintf('Deng entropy = %.10f bits\n', ...
        entropyValues(s));

    fprintf('Decision: theta%d\n', ...
        decisionIndices(s));

end

%% ========================================================================
% 11. AH-CWEC Inter-Cluster Fusion
% =========================================================================

% Fuse the four reconstructed cluster-level BPAs:
%
% mComp (+) m5 (+) m6 (+) m7
%
% All original BPAs contribute to the reconstructed evidence.
% However, only four cluster-level BPAs participate in fusion.

fprintf('\n');
fprintf('=========================================================\n');
fprintf('                 AH-CWEC Fusion\n');
fprintf('=========================================================\n');

mAHCWEC = fuse_bpa_matrix( ...
    Mcluster,focalSets);

finalMasses(Nmethod,:) = mAHCWEC;

BetP(Nmethod,:) = pignistic_transform( ...
    mAHCWEC,focalSets,K);

entropyValues(Nmethod) = deng_entropy( ...
    mAHCWEC,focalSets);

[maximumBetP(Nmethod),decisionIndices(Nmethod)] = ...
    max(BetP(Nmethod,:));

fprintf('\nAH-CWEC:\n');

fprintf('Original contributing sources: %d\n', ...
    Nsource);

fprintf('Reconstructed sources: %d\n', ...
    Ncluster);

fprintf('Combination operations: %d\n', ...
    Ncluster-1);

for k = 1:K

    fprintf('BetP(theta%d) = %.10f\n', ...
        k,BetP(Nmethod,k));

end

fprintf('Deng entropy = %.10f bits\n', ...
    entropyValues(Nmethod));

fprintf('Decision: theta%d\n', ...
    decisionIndices(Nmethod));

%% ========================================================================
% 12. Final BetP Comparison
% =========================================================================

fprintf('\n');
fprintf('=========================================================\n');
fprintf('              Final BetP Comparison\n');
fprintf('=========================================================\n');

fprintf('%-24s %12s %12s %12s %10s\n', ...
    'Method', ...
    'BetP(theta1)', ...
    'BetP(theta2)', ...
    'BetP(theta3)', ...
    'Decision');

fprintf('%s\n',repmat('-',1,80));

for s = 1:Nmethod

    fprintf('%-24s %12.6f %12.6f %12.6f %10s\n', ...
        stageNames{s}, ...
        BetP(s,1), ...
        BetP(s,2), ...
        BetP(s,3), ...
        sprintf('theta%d',decisionIndices(s)));

end

%% ========================================================================
% 13. Progressive BetP Changes
% =========================================================================

% Each row corresponds to a consecutive removal transition:
%
%   Full D-S -> Remove m4
%   Remove m4 -> Remove m4,m3
%   Remove m4,m3 -> Remove m4,m3,m2

deltaBetP = diff(BetP(1:Nremoval,:),1,1);

% Differences relative to Full D-S.

deltaFromFull = ...
    BetP(1:Nremoval,:)-BetP(1,:);

absoluteChanges = abs(deltaBetP);

L1changes = sum(absoluteChanges,2);

TVchanges = 0.5*L1changes;

fprintf('\n');
fprintf('=========================================================\n');
fprintf('             Progressive BetP Changes\n');
fprintf('=========================================================\n');

for s = 1:Nremoval-1

    fprintf('\nStage %d -> Stage %d\n',s,s+1);

    for k = 1:K

        fprintf('Delta BetP(theta%d) = %+.10f\n', ...
            k,deltaBetP(s,k));

    end

    fprintf('L1 change = %.10f\n', ...
        L1changes(s));

    fprintf('Total variation = %.10f\n', ...
        TVchanges(s));

end

%% ========================================================================
% 14. Monotonicity Analysis
% =========================================================================

% The monotonic trends are observations specific to this
% numerical example, rather than universal theoretical
% properties of evidence removal.

decreasingTheta1 = ...
    all(deltaBetP(:,1) < -tol);

increasingTheta2 = ...
    all(deltaBetP(:,2) > tol);

increasingTheta3 = ...
    all(deltaBetP(:,3) > tol);

fprintf('\n');
fprintf('=========================================================\n');
fprintf('               Monotonicity Analysis\n');
fprintf('=========================================================\n');

fprintf('BetP(theta1) strictly decreasing: %d\n', ...
    decreasingTheta1);

fprintf('BetP(theta2) strictly increasing: %d\n', ...
    increasingTheta2);

fprintf('BetP(theta3) strictly increasing: %d\n', ...
    increasingTheta3);

%% ========================================================================
% 15. AH-CWEC Comparison
% =========================================================================

% Compare AH-CWEC with:
%
%   A. Full D-S
%   B. Final removal stage
%
% Both AH-CWEC and final removal use four evidence sources
% in the final fusion.
%
% Their difference is that AH-CWEC retains weighted
% contributions from all original cluster members.

BetPFull = BetP(1,:);

BetPFinalRemoval = BetP(Nremoval,:);

BetPAHCWEC = BetP(Nmethod,:);

deltaAHvsFull = ...
    BetPAHCWEC-BetPFull;

deltaAHvsRemoval = ...
    BetPAHCWEC-BetPFinalRemoval;

L1AHvsFull = sum(abs(deltaAHvsFull));

L1AHvsRemoval = sum(abs(deltaAHvsRemoval));

TVAHvsFull = 0.5*L1AHvsFull;

TVAHvsRemoval = 0.5*L1AHvsRemoval;

maxDiffAHvsRemoval = ...
    max(abs(deltaAHvsRemoval));

fprintf('\n');
fprintf('=========================================================\n');
fprintf('                AH-CWEC Comparison\n');
fprintf('=========================================================\n');

fprintf('\nAH-CWEC minus Full D-S:\n');

for k = 1:K

    fprintf('Delta BetP(theta%d) = %+.10f\n', ...
        k,deltaAHvsFull(k));

end

fprintf('Total variation = %.10f\n', ...
    TVAHvsFull);

fprintf('\nAH-CWEC minus final removal:\n');

for k = 1:K

    fprintf('Delta BetP(theta%d) = %+.10f\n', ...
        k,deltaAHvsRemoval(k));

end

fprintf('Total variation = %.10f\n', ...
    TVAHvsRemoval);

fprintf('Maximum absolute difference = %.10f\n', ...
    maxDiffAHvsRemoval);

%% ========================================================================
% 16. Jousselme Similarity Matrix
% =========================================================================

D = zeros(F,F);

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

assert(min(eig(D)) >= -tol, ...
    'Invalid Jousselme similarity matrix.');

%% ========================================================================
% 17. Jousselme Distance Analysis
% =========================================================================

% Distance from Full D-S for each configuration.

distanceFromFull = zeros(Nmethod,1);

for s = 1:Nmethod

    distanceFromFull(s) = jousselme_distance( ...
        finalMasses(s,:), ...
        finalMasses(1,:), ...
        D);

end

% Distance between AH-CWEC and final simple removal.

distanceAHvsRemoval = jousselme_distance( ...
    finalMasses(Nmethod,:), ...
    finalMasses(Nremoval,:), ...
    D);

% Deng entropy difference relative to Full D-S.

entropyDifferenceFromFull = ...
    entropyValues-entropyValues(1);

fprintf('\n');
fprintf('=========================================================\n');
fprintf('             Jousselme Distance Analysis\n');
fprintf('=========================================================\n');

for s = 1:Nmethod

    fprintf('%-24s : %.10f\n', ...
        stageNames{s},distanceFromFull(s));

end

fprintf('\nAH-CWEC vs final removal: %.10f\n', ...
    distanceAHvsRemoval);

%% ========================================================================
% 18. Boundary Consistency Verification
% =========================================================================

% When c = Nsource, every cluster contains one evidence source.
% Weighted soft compression must preserve the original BPAs.

boundaryClusters = num2cell((1:Nsource)');

[Mboundary,boundaryWeights] = ...
    weighted_soft_compression( ...
        M,boundaryClusters,baseWeights,tol);

mBoundary = fuse_bpa_matrix( ...
    Mboundary,focalSets);

BetPBoundary = pignistic_transform( ...
    mBoundary,focalSets,K);

boundaryWeightError = ...
    max(abs(boundaryWeights-1));

boundaryBPAError = ...
    max(abs(Mboundary(:)-M(:)));

boundaryFusionError = ...
    max(abs(mBoundary-finalMasses(1,:)));

boundaryBetPError = ...
    max(abs(BetPBoundary-BetPFull));

assert(boundaryWeightError < 1e-9, ...
    'Boundary weight consistency failed.');

assert(boundaryBPAError < 1e-9, ...
    'Boundary BPA consistency failed.');

assert(boundaryFusionError < 1e-9, ...
    'Boundary fusion consistency failed.');

assert(boundaryBetPError < 1e-9, ...
    'Boundary BetP consistency failed.');

fprintf('\n--- Boundary Consistency ---\n');

fprintf('Weight error : %.12e\n', ...
    boundaryWeightError);

fprintf('BPA error    : %.12e\n', ...
    boundaryBPAError);

fprintf('Fusion error : %.12e\n', ...
    boundaryFusionError);

fprintf('BetP error   : %.12e\n', ...
    boundaryBetPError);

%% ========================================================================
% 19. Final Numerical Validation
% =========================================================================

validate_bpa_matrix(finalMasses,tol);

assert(all(isfinite(BetP(:))), ...
    'Non-finite BetP values detected.');

assert(all(BetP(:) >= -tol), ...
    'Negative pignistic probabilities detected.');

assert(all(abs(sum(BetP,2)-1) < 1e-9), ...
    'BetP normalization failed.');

assert(all(isfinite(entropyValues)), ...
    'Invalid Deng entropy values.');

assert(all(isfinite(distanceFromFull)), ...
    'Invalid Jousselme distance values.');

fprintf('\nAll numerical validation tests passed.\n');

%% ========================================================================
% 20. Prepare Excel Output
% =========================================================================

% Delete the old workbook only after numerical validation.
% This prevents outdated sheets from remaining in the workbook.

if exist(excelFile,'file') == 2

    delete(excelFile);

end

%% ========================================================================
% 21. Excel Export: Original BPAs
% =========================================================================

T1 = array2table( ...
    M, ...
    'VariableNames',focalNames);

T1 = addvars( ...
    T1, ...
    sourceNames, ...
    'Before',1, ...
    'NewVariableNames','Evidence');

writetable( ...
    T1,excelFile, ...
    'Sheet','Original_BPAs');

%% ========================================================================
% 22. Excel Export: Feature Weights
% =========================================================================

T2 = table( ...
    sourceNames, ...
    alpha, ...
    Q_tilde, ...
    baseWeights, ...
    clusterID, ...
    localWeights, ...
    'VariableNames',{
        'Evidence'
        'Illustrative_OOF_BA'
        'Illustrative_Normalized_MI'
        'Base_Weight'
        'Cluster_ID'
        'Local_Weight'
    });

writetable( ...
    T2,excelFile, ...
    'Sheet','Feature_Weights');

%% ========================================================================
% 23. Excel Export: Compressed BPA
% =========================================================================

T3 = array2table( ...
    mComp, ...
    'VariableNames',focalNames);

T3 = addvars( ...
    T3, ...
    {'C1_Compressed'}, ...
    'Before',1, ...
    'NewVariableNames','Cluster');

writetable( ...
    T3,excelFile, ...
    'Sheet','Compressed_BPA');

%% ========================================================================
% 24. Excel Export: Cluster BPAs
% =========================================================================

T4 = array2table( ...
    Mcluster, ...
    'VariableNames',focalNames);

T4 = addvars( ...
    T4, ...
    clusterNames, ...
    'Before',1, ...
    'NewVariableNames','Cluster');

writetable( ...
    T4,excelFile, ...
    'Sheet','Cluster_BPAs');

%% ========================================================================
% 25. Excel Export: Compression Matrix
% =========================================================================

T5 = array2table( ...
    W, ...
    'VariableNames',sourceNames);

T5 = addvars( ...
    T5, ...
    clusterNames, ...
    'Before',1, ...
    'NewVariableNames','Cluster');

writetable( ...
    T5,excelFile, ...
    'Sheet','Compression_Matrix');

%% ========================================================================
% 26. Excel Export: Final Fusion BPAs
% =========================================================================

T6 = array2table( ...
    finalMasses, ...
    'VariableNames',focalNames);

T6 = addvars( ...
    T6, ...
    stageNames, ...
    'Before',1, ...
    'NewVariableNames','Method');

writetable( ...
    T6,excelFile, ...
    'Sheet','Final_Fusion_BPAs');

%% ========================================================================
% 27. Excel Export: BetP Comparison
% =========================================================================

decisionNames = cell(Nmethod,1);

for s = 1:Nmethod

    decisionNames{s} = sprintf( ...
        'theta%d',decisionIndices(s));

end

T7 = table( ...
    stageNames, ...
    evidenceCounts, ...
    originalContributionCounts, ...
    combinationCounts, ...
    BetP(:,1), ...
    BetP(:,2), ...
    BetP(:,3), ...
    maximumBetP, ...
    entropyValues, ...
    decisionNames, ...
    'VariableNames',{
        'Method'
        'Evidence_Count'
        'Original_Contributing_Sources'
        'Combination_Operations'
        'BetP_theta1'
        'BetP_theta2'
        'BetP_theta3'
        'Maximum_BetP'
        'Deng_Entropy'
        'Decision'
    });

writetable( ...
    T7,excelFile, ...
    'Sheet','BetP_Comparison');

%% ========================================================================
% 28. Excel Export: Progressive Gradient
% =========================================================================

transitionNames = {
    'Full_to_Remove_m4'
    'Remove_m4_to_Remove_m3'
    'Remove_m3_to_Remove_m2'
};

T8 = table( ...
    transitionNames, ...
    deltaBetP(:,1), ...
    deltaBetP(:,2), ...
    deltaBetP(:,3), ...
    L1changes, ...
    TVchanges, ...
    'VariableNames',{
        'Transition'
        'Delta_BetP_theta1'
        'Delta_BetP_theta2'
        'Delta_BetP_theta3'
        'L1_Change'
        'Total_Variation'
    });

writetable( ...
    T8,excelFile, ...
    'Sheet','Progressive_Gradient');

%% ========================================================================
% 29. Excel Export: Changes from Full D-S
% =========================================================================

T9 = table( ...
    stageNames(1:Nremoval), ...
    removedCounts, ...
    deltaFromFull(:,1), ...
    deltaFromFull(:,2), ...
    deltaFromFull(:,3), ...
    'VariableNames',{
        'Method'
        'Removed_Count'
        'Delta_BetP_theta1'
        'Delta_BetP_theta2'
        'Delta_BetP_theta3'
    });

writetable( ...
    T9,excelFile, ...
    'Sheet','Changes_From_Full');

%% ========================================================================
% 30. Excel Export: Belief Metrics
% =========================================================================

T10 = table( ...
    stageNames, ...
    distanceFromFull, ...
    entropyValues, ...
    entropyDifferenceFromFull, ...
    'VariableNames',{
        'Method'
        'Jousselme_From_Full'
        'Deng_Entropy'
        'Entropy_Difference_From_Full'
    });

writetable( ...
    T10,excelFile, ...
    'Sheet','Belief_Metrics');

%% ========================================================================
% 31. Excel Export: AH-CWEC Comparison
% =========================================================================

comparisonNames = {
    'AH_CWEC_minus_Full_DS'
    'AH_CWEC_minus_Final_Removal'
};

comparisonDelta = [
    deltaAHvsFull;
    deltaAHvsRemoval
];

comparisonTV = [
    TVAHvsFull;
    TVAHvsRemoval
];

comparisonJousselme = [
    distanceFromFull(Nmethod);
    distanceAHvsRemoval
];

T11 = table( ...
    comparisonNames, ...
    comparisonDelta(:,1), ...
    comparisonDelta(:,2), ...
    comparisonDelta(:,3), ...
    comparisonTV, ...
    comparisonJousselme, ...
    'VariableNames',{
        'Comparison'
        'Delta_BetP_theta1'
        'Delta_BetP_theta2'
        'Delta_BetP_theta3'
        'Total_Variation'
        'Jousselme_Distance'
    });

writetable( ...
    T11,excelFile, ...
    'Sheet','AHCWEC_Comparison');

%% ========================================================================
% 32. Excel Export: Summary Metrics
% =========================================================================

compressionRatio = ...
    100*(1-Ncluster/Nsource);

combinationReduction = ...
    100*(1-(Ncluster-1)/(Nsource-1));

metricNames = {
    'Original_Evidence_Sources'
    'AH_CWEC_Clusters'
    'Compression_Ratio_Percent'
    'Full_DS_Combination_Operations'
    'AH_CWEC_Combination_Operations'
    'Combination_Reduction_Percent'
    'Theta1_Strictly_Decreasing'
    'Theta2_Strictly_Increasing'
    'Theta3_Strictly_Increasing'
    'AH_vs_Full_TV'
    'AH_vs_Final_Removal_TV'
    'AH_vs_Final_Removal_Max_Absolute_Difference'
    'AH_vs_Full_Jousselme'
    'AH_vs_Final_Removal_Jousselme'
    'Weight_Consistency_Error'
    'Singleton_Consistency_Error'
    'Boundary_Weight_Error'
    'Boundary_BPA_Error'
    'Boundary_Fusion_Error'
    'Boundary_BetP_Error'
};

metricValues = [
    Nsource
    Ncluster
    compressionRatio
    Nsource-1
    Ncluster-1
    combinationReduction
    double(decreasingTheta1)
    double(increasingTheta2)
    double(increasingTheta3)
    TVAHvsFull
    TVAHvsRemoval
    maxDiffAHvsRemoval
    distanceFromFull(Nmethod)
    distanceAHvsRemoval
    weightConsistencyError
    singletonError
    boundaryWeightError
    boundaryBPAError
    boundaryFusionError
    boundaryBetPError
];

T12 = table( ...
    metricNames, ...
    metricValues, ...
    'VariableNames',{
        'Metric'
        'Value'
    });

writetable( ...
    T12,excelFile, ...
    'Sheet','Summary_Metrics');

%% ========================================================================
% 33. Excel Export: Experimental Configuration
% =========================================================================

settingNames = {
    'Experiment'
    'Weighting_Mechanism'
    'Feature_Indicators'
    'Cluster_Configuration'
    'Removal_Order'
    'Weight_Epsilon'
    'Compression_Method'
    'Fusion_Operator'
    'Decision_Method'
    'Nested_CV'
    'Output_Directory'
    'Interpretation'
};

settingValues = {
    'Progressive redundancy removal'
    'OOF Balanced Accuracy + Mutual Information'
    'Prescribed illustrative indicators, not empirical estimates'
    'Prescribed four-cluster configuration'
    'm4 -> m3 -> m2'
    num2str(epsilon1)
    'Locally normalized weighted convex aggregation'
    'Dempster combination'
    'Pignistic probability transformation'
    'Not evaluated in this numerical example'
    outputDir
    'Illustration of repeated support and soft compression'
};

T13 = table( ...
    settingNames, ...
    settingValues, ...
    'VariableNames',{
        'Setting'
        'Value'
    });

writetable( ...
    T13,excelFile, ...
    'Sheet','Experiment_Config');

%% ========================================================================
% 34. Plot: Progressive BetP Changes
% =========================================================================

% Plot design:
%
%   Solid lines:
%       Progressive redundancy removal.
%
%   Dashed horizontal lines:
%       AH-CWEC reference results.
%
%   Hollow diamonds:
%       AH-CWEC final probabilities.
%
%   All fonts:
%       Times New Roman.
%
%   No internal figure title.

figureHandle = figure( ...
    'Color','w', ...
    'Position',[100 100 1150 700]);

ax = axes('Parent',figureHandle);

hold(ax,'on');

%% ------------------------------------------------------------------------
% X positions
% -------------------------------------------------------------------------

xRemoval = 0:3;

xAH = 4.2;

%% ------------------------------------------------------------------------
% Colors and markers
% -------------------------------------------------------------------------

colors = [
    0.13 0.38 0.70;
    0.85 0.33 0.20;
    0.22 0.60 0.40
];

markersRemoval = {
    'o'
    's'
    '^'
};

%% ------------------------------------------------------------------------
% Progressive removal curves
% -------------------------------------------------------------------------

hRemoval = gobjects(K,1);

for k = 1:K

    hRemoval(k) = plot( ...
        ax, ...
        xRemoval, ...
        BetP(1:Nremoval,k), ...
        '-', ...
        'Color',colors(k,:), ...
        'LineWidth',2.2, ...
        'Marker',markersRemoval{k}, ...
        'MarkerSize',8, ...
        'MarkerFaceColor',colors(k,:), ...
        'DisplayName',sprintf( ...
            'Progressive removal: BetP(\\theta_%d)',k));

end

%% ------------------------------------------------------------------------
% AH-CWEC horizontal reference lines
% -------------------------------------------------------------------------

for k = 1:K

    plot( ...
        ax, ...
        [xRemoval(1),xAH], ...
        [BetP(Nmethod,k),BetP(Nmethod,k)], ...
        '--', ...
        'Color',colors(k,:), ...
        'LineWidth',1.6, ...
        'HandleVisibility','off');

end

%% ------------------------------------------------------------------------
% Explicit AH-CWEC points
% -------------------------------------------------------------------------

for k = 1:K

    plot( ...
        ax, ...
        xAH, ...
        BetP(Nmethod,k), ...
        'd', ...
        'Color',colors(k,:), ...
        'MarkerSize',9, ...
        'MarkerFaceColor','w', ...
        'LineWidth',1.8, ...
        'HandleVisibility','off');

end

%% ------------------------------------------------------------------------
% Separator
% -------------------------------------------------------------------------

xline( ...
    ax, ...
    3.6, ...
    ':', ...
    'Color',[0.45 0.45 0.45], ...
    'LineWidth',1.2, ...
    'HandleVisibility','off');

%% ------------------------------------------------------------------------
% Numeric labels for progressive removal points
% -------------------------------------------------------------------------

for i = 1:numel(xRemoval)

    % theta1: label above the marker.

    text( ...
        ax, ...
        xRemoval(i), ...
        BetP(i,1)+0.020, ...
        sprintf('%.4f',BetP(i,1)), ...
        'Color',colors(1,:), ...
        'FontName','Times New Roman', ...
        'FontSize',10, ...
        'HorizontalAlignment','center');

    % theta2: label below the marker.

    text( ...
        ax, ...
        xRemoval(i), ...
        BetP(i,2)-0.035, ...
        sprintf('%.4f',BetP(i,2)), ...
        'Color',colors(2,:), ...
        'FontName','Times New Roman', ...
        'FontSize',10, ...
        'HorizontalAlignment','center');

    % theta3: label above and slightly to the right.

    text( ...
        ax, ...
        xRemoval(i)+0.02, ...
        BetP(i,3)+0.018, ...
        sprintf('%.4f',BetP(i,3)), ...
        'Color',colors(3,:), ...
        'FontName','Times New Roman', ...
        'FontSize',10, ...
        'HorizontalAlignment','left');

end

%% ------------------------------------------------------------------------
% Numeric labels for AH-CWEC
% -------------------------------------------------------------------------

for k = 1:K

    text( ...
        ax, ...
        xAH+0.10, ...
        BetP(Nmethod,k), ...
        sprintf('AH-CWEC: %.4f',BetP(Nmethod,k)), ...
        'Color',colors(k,:), ...
        'FontName','Times New Roman', ...
        'FontSize',10, ...
        'HorizontalAlignment','left', ...
        'VerticalAlignment','middle');

end

%% ------------------------------------------------------------------------
% Additional figure annotations
% -------------------------------------------------------------------------

text( ...
    ax, ...
    1.4,0.72, ...
    'Solid lines: Progressive redundancy removal', ...
    'FontName','Times New Roman', ...
    'FontSize',11, ...
    'Color',[0.20 0.20 0.20], ...
    'HorizontalAlignment','center');

text( ...
    ax, ...
    1.4,0.68, ...
    'Dashed lines: AH-CWEC reference results', ...
    'FontName','Times New Roman', ...
    'FontSize',11, ...
    'Color',[0.20 0.20 0.20], ...
    'HorizontalAlignment','center');

%% ------------------------------------------------------------------------
% Axes settings
% -------------------------------------------------------------------------

set(ax, ...
    'XTick',[0 1 2 3 xAH], ...
    'XTickLabel',stageLabels, ...
    'TickLabelInterpreter','tex', ...
    'FontName','Times New Roman', ...
    'FontSize',12, ...
    'LineWidth',1.1);

xlabel( ...
    ax, ...
    'Configuration', ...
    'FontName','Times New Roman', ...
    'FontSize',14);

ylabel( ...
    ax, ...
    'Pignistic Probability', ...
    'FontName','Times New Roman', ...
    'FontSize',14);

% No title is added.

ylim(ax,[0 0.78]);

xlim(ax,[-0.25 5.30]);

grid(ax,'on');

box(ax,'on');

legend( ...
    ax, ...
    hRemoval, ...
    'Location','northeast', ...
    'FontName','Times New Roman', ...
    'FontSize',10, ...
    'Interpreter','tex');

hold(ax,'off');

%% ========================================================================
% 35. Export Figures
% =========================================================================

% Explicitly remove old figures before exporting.
% The output filenames remain unchanged.

if exist(figurePNG,'file') == 2

    delete(figurePNG);

end

if exist(figurePDF,'file') == 2

    delete(figurePDF);

end

drawnow;

exportgraphics( ...
    figureHandle, ...
    figurePNG, ...
    'Resolution',300);

exportgraphics( ...
    figureHandle, ...
    figurePDF, ...
    'ContentType','vector');

%% ========================================================================
% 36. Final Console Summary
% =========================================================================

fprintf('\n');
fprintf('=========================================================\n');
fprintf('              EXPERIMENT SUMMARY\n');
fprintf('=========================================================\n');

fprintf('\nRemoval order:\n');

fprintf('m4 -> m3 -> m2\n');

fprintf('\nMonotonicity analysis:\n');

fprintf('theta1 decreasing: %d\n', ...
    decreasingTheta1);

fprintf('theta2 increasing: %d\n', ...
    increasingTheta2);

fprintf('theta3 increasing: %d\n', ...
    increasingTheta3);

fprintf('\nAH-CWEC comparison:\n');

fprintf('Original contributing sources: %d\n', ...
    Nsource);

fprintf('Reconstructed evidence sources: %d\n', ...
    Ncluster);

fprintf('Compression ratio: %.4f%%\n', ...
    compressionRatio);

fprintf('Combination reduction: %.4f%%\n', ...
    combinationReduction);

fprintf('\nAH-CWEC vs Full D-S:\n');

fprintf('Total variation: %.10f\n', ...
    TVAHvsFull);

fprintf('Jousselme distance: %.10f\n', ...
    distanceFromFull(Nmethod));

fprintf('\nAH-CWEC vs final removal:\n');

fprintf('Total variation: %.10f\n', ...
    TVAHvsRemoval);

fprintf('Jousselme distance: %.10f\n', ...
    distanceAHvsRemoval);

fprintf('\nBoundary consistency:\n');

fprintf('Maximum fusion error: %.12e\n', ...
    boundaryFusionError);

fprintf('\nGenerated files:\n');

fprintf('%s\n',excelFile);

fprintf('%s\n',figurePNG);

fprintf('%s\n',figurePDF);

fprintf('\nNOTE:\n');

fprintf(['The clusters and feature indicators are prescribed ' ...
    'for numerical illustration.\n']);

fprintf(['This experiment does not evaluate nested-CV selection ' ...
    'or empirical weight estimation.\n']);

fprintf(['The observed trends are specific to the prescribed ' ...
    'numerical example.\n']);

fprintf('\n=========================================================\n');
fprintf(' All experiments completed successfully.\n');
fprintf('=========================================================\n\n');

end

%% ========================================================================
% Local Function 1:
% Weighted Soft Compression
% =========================================================================

function [Mcluster,localWeights,clusterID,W] = ...
    weighted_soft_compression( ...
        M,clusters,baseWeights,tol)

[Nsource,F] = size(M);

Ncluster = numel(clusters);

baseWeights = baseWeights(:);

assert(numel(baseWeights) == Nsource, ...
    'Feature weight dimension mismatch.');

assert(all(isfinite(baseWeights)), ...
    'Invalid feature weights.');

assert(all(baseWeights > 0), ...
    'Feature weights must be positive.');

localWeights = zeros(Nsource,1);

clusterID = zeros(Nsource,1);

memberCount = zeros(Nsource,1);

W = zeros(Ncluster,Nsource);

%% Construct the compression matrix.

for q = 1:Ncluster

    idx = clusters{q}(:);

    assert(~isempty(idx), ...
        'Empty cluster detected.');

    assert(all(idx >= 1 & idx <= Nsource), ...
        'Invalid cluster indices.');

    assert(all(idx == floor(idx)), ...
        'Cluster indices must be integers.');

    assert(numel(unique(idx)) == numel(idx), ...
        'Duplicate members within a cluster.');

    memberCount(idx) = ...
        memberCount(idx)+1;

    % Local normalization.

    w = baseWeights(idx);

    w = w/sum(w);

    localWeights(idx) = w;

    clusterID(idx) = q;

    W(q,idx) = w.';

end

assert(all(memberCount == 1), ...
    'Invalid cluster partition.');

assert(all(abs(sum(W,2)-1) < tol), ...
    'Local weights are not normalized.');

%% Weighted convex aggregation.

Mcluster = W*M;

%% Numerical safeguard.

for q = 1:Ncluster

    mq = max(Mcluster(q,:),0);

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
    'Negative BPA values detected.');

assert(all(abs(sum(M,2)-1) < tol), ...
    'BPA normalization failed.');

end

%% ========================================================================
% Local Function 3:
% Sequential Dempster Fusion
% =========================================================================

function mFinal = fuse_bpa_matrix(M,focalSets)

Nsource = size(M,1);

assert(Nsource >= 1, ...
    'No evidence sources available.');

mFinal = M(1,:);

for i = 2:Nsource

    mFinal = dempster_combine( ...
        mFinal,M(i,:),focalSets);

end

end

%% ========================================================================
% Local Function 4:
% Dempster Combination Rule
% =========================================================================

function mOut = dempster_combine(m1,m2,focalSets)

m1 = m1(:);

m2 = m2(:);

F = numel(m1);

assert(numel(m2) == F, ...
    'BPA dimension mismatch.');

assert(size(focalSets,1) == F, ...
    'Focal element dimension mismatch.');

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

        contribution = m1(i)*m2(j);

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

mOut = max(mOut,0);

s = sum(mOut);

assert(isfinite(s) && s > 0, ...
    'Invalid fused BPA.');

mOut = mOut/s;

mOut = mOut(:).';

end

%% ========================================================================
% Local Function 5:
% Pignistic Probability Transformation
% =========================================================================

function BetP = pignistic_transform(m,focalSets,K)

m = m(:);

F = numel(m);

assert(size(focalSets,1) == F, ...
    'Focal element dimension mismatch.');

BetP = zeros(1,K);

for i = 1:F

    cardinality = sum(focalSets(i,:));

    if cardinality == 0
        continue;
    end

    for k = 1:K

        if focalSets(i,k) == 1

            BetP(k) = ...
                BetP(k)+m(i)/cardinality;

        end

    end

end

s = sum(BetP);

assert(isfinite(s) && s > 0, ...
    'Invalid pignistic probability distribution.');

BetP = BetP/s;

end

%% ========================================================================
% Local Function 6:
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
    m(valid).* ...
    log2( ...
        m(valid)./ ...
        (2.^cardinalities(valid)-1)));

end

%% ========================================================================
% Local Function 7:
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

distanceSquared = max(0,distanceSquared);

d = sqrt(distanceSquared);

end