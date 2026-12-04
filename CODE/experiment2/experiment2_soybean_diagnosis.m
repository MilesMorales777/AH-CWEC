%% ================================================================
% Experiment_Soybean_Diagnosis.m
%
% Soybean Diagnostic Experiment
%
% Methods:
%   1. Full D-S
%   2. Kendall + Fisher (W2)
%   3. Kendall + MI     (W4)
%   4. Equal Weight
%
% Experimental settings:
%   Outer CV       : 20 runs x 5-fold
%   Reliability CV : 3-fold
%   Reliability    : OOF Balanced Accuracy
%   Cluster number : c_max = 1
%
% Both weighted methods share identical OOF reliability estimates.
% Only the discriminability indicator is changed.
%
% Outputs (overwrite existing files):
%   Experiment_Soybean_Diagnosis.xlsx
%   Experiment_Soybean_Diagnosis.mat
%   Soybean_Weight_Comparison.pdf
%   Soybean_Confusion_Matrix.pdf
%   Soybean_Fisher_MI_Confusion_Matrix.pdf
%
% Dependencies:
%   ClusterCompressA_Kendall_MI.m (final W4 version)
%   Gaussian_BPA.m
%   DS_matrix_combination.m
%% ================================================================

clc;
clear;
close all;

%% 1. Configuration

num_runs = 20;
Kfold = 5;
base_seed = 2026;

reliability_folds = 3;
inner_seed_offset = 10000;
reliability_seed_offset = 50000;

K = 4;
c_max = 1;

mode = 'default';
sim_mode = 'exact';

method_names = {
    'Full D-S'
    'Kendall + Fisher'
    'Kendall + MI'
    'Equal Weight'
};

num_methods = numel(method_names);

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);

data_file = fullfile(code_dir,'soybean.xlsx');

output_file = fullfile(parent_dir, ...
    'Experiment_Soybean_Diagnosis.xlsx');

mat_file = fullfile(parent_dir, ...
    'Experiment_Soybean_Diagnosis.mat');

figure_file = fullfile(parent_dir, ...
    'Soybean_Weight_Comparison.pdf');

cm_file = fullfile(parent_dir, ...
    'Soybean_Confusion_Matrix.pdf');

cm_fisher_mi_file = fullfile(parent_dir, ...
    'Soybean_Fisher_MI_Confusion_Matrix.pdf');

addpath(code_dir);

required = {
    'ClusterCompressA_Kendall_MI'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required)

    assert(exist(required{i},'file') ~= 0, ...
        'Missing dependency: %s.m',required{i});

end

use_gaussian_bpa = true;

%% 2. Load Soybean Dataset

assert(isfile(data_file), ...
    'Dataset not found: %s',data_file);

T = readtable(data_file);

[N,n_cols] = size(T);

d = n_cols-1;
nF = 2^K-1;

X = zeros(N,d);

for f = 1:d

    col = T{:,f};

    if isnumeric(col) || islogical(col)

        X(:,f) = double(col);

    else

        X(:,f) = str2double(string(col));

    end

end

assert(all(isfinite(X(:))), ...
    'Dataset contains invalid numerical values.');

y_cat = categorical(T{:,end});

classes = categories(y_cat);

assert(numel(classes) == K, ...
    'Incorrect number of classes.');

assert(~any(isundefined(y_cat)), ...
    'Missing class labels.');

y = double(y_cat);
y = y(:);

class_counts = accumarray(y,1,[K,1]);

assert(all(class_counts >= Kfold), ...
    'Insufficient samples for stratified CV.');

fprintf('====================================================\n');
fprintf('Soybean Diagnostic Experiment\n');
fprintf('====================================================\n');
fprintf('Samples        : %d\n',N);
fprintf('Features       : %d\n',d);
fprintf('Classes        : %d\n',K);
fprintf('Clusters       : %d\n',c_max);
fprintf('Runs           : %d\n',num_runs);
fprintf('Outer CV       : %d-fold\n',Kfold);
fprintf('Reliability CV : %d-fold\n',reliability_folds);
fprintf('Reliability    : OOF Balanced Accuracy\n');
fprintf('====================================================\n');

disp(table(string(classes),class_counts, ...
    'VariableNames',{'Class','SampleCount'}));

%% 3. Result Containers

ACC = zeros(num_runs,Kfold,num_methods);
Brier = zeros(num_runs,Kfold,num_methods);
Confidence = zeros(num_runs,Kfold,num_methods);

n_records = num_runs*Kfold;

Weight_Fisher = zeros(n_records,d);
Weight_MI = zeros(n_records,d);

Score_Fisher = nan(n_records,d);
Score_MI = nan(n_records,d);
Raw_MI = nan(n_records,d);

Alpha_Fisher = nan(n_records,d);
Alpha_MI = nan(n_records,d);

Feature_Accuracy = zeros(n_records,d);
Feature_TrueProb = zeros(n_records,d);

SmallSigma = zeros(n_records,d);
UniformFallback = zeros(n_records,d);

Fisher_Proxy = zeros(n_records,d);
Discrete_MI_Proxy = zeros(n_records,d);

Weight_Error = zeros(n_records,2);

Gaussian_Means = zeros(n_records,K,d);
Gaussian_Stds = zeros(n_records,K,d);

Models_Fisher = cell(n_records,1);
Models_MI = cell(n_records,1);

Predictions = zeros(N,num_runs,num_methods);
BetP = zeros(N,K,num_runs,num_methods);

Fold_Assignment = zeros(N,num_runs);

PPT = build_ppt(K);

record = 0;

%% ================================================================
% 4. Repeated Stratified Cross-Validation
%% ================================================================

for run = 1:num_runs

    rng(base_seed+run-1,'twister');

    cv = cvpartition(y,'KFold',Kfold);

    for fold = 1:Kfold

        record = record+1;

        train_idx = training(cv,fold);
        test_idx = test(cv,fold);

        assert(~any(train_idx & test_idx), ...
            'Outer training/test overlap.');

        Fold_Assignment(test_idx,run) = fold;

        X_train = X(train_idx,:);
        y_train = y(train_idx);

        X_test = X(test_idx,:);
        y_test = y(test_idx);

        n_test = numel(y_test);

        %% 4.1 Estimate Gaussian Parameters

        means = zeros(K,d);
        stds = zeros(K,d);

        for k = 1:K

            Xk = X_train(y_train == k,:);

            assert(~isempty(Xk), ...
                'Missing class in outer training data.');

            means(k,:) = mean(Xk,1);
            stds(k,:) = std(Xk,0,1);

        end

        invalid_sigma = ...
            ~isfinite(stds) | stds <= 1e-12;

        SmallSigma(record,:) = sum(invalid_sigma,1);

        stds(invalid_sigma) = 1e-10;

        Gaussian_Means(record,:,:) = ...
            reshape(means,1,K,d);

        Gaussian_Stds(record,:,:) = ...
            reshape(stds,1,K,d);

        %% 4.2 Shared OOF Reliability Estimation

        opts = struct( ...
            'reliability_folds',reliability_folds, ...
            'reliability_seed', ...
                base_seed+inner_seed_offset+ ...
                (run-1)*Kfold+fold+ ...
                reliability_seed_offset);

        %% 4.3 Train Final MI Model (W4)

        model_m = ClusterCompressA_Kendall_MI( ...
            'train', ...
            X_train,y_train,means,stds,K, ...
            mode,c_max,sim_mode,opts);

        assert(strcmp(model_m.weight_mode,'W4'), ...
            'The final W4 implementation is required.');

        assert(max(abs( ...
            model_m.alpha_f(:)- ...
            model_m.oof_balanced_accuracy(:))) ...
            <= 1e-12, ...
            'Reliability must be OOF Balanced Accuracy.');

        %% 4.4 Construct Matched Fisher Model (W2)
        %
        % Inherit the same reliability estimates, OOF partitions
        % and cluster structure from W4.
        %
        % Only the discriminability indicator is replaced.

        model_f = make_fisher_model( ...
            model_m,means,stds);

        assert(isequal( ...
            model_f.alpha_f,model_m.alpha_f), ...
            'Fisher and MI reliability estimates differ.');

        assert(isequal( ...
            model_f.oof_assignment, ...
            model_m.oof_assignment), ...
            'Fisher and MI OOF partitions differ.');

        assert(model_f.c == 1 && model_m.c == 1, ...
            'Both models must contain exactly one cluster.');

        Models_Fisher{record} = model_f;
        Models_MI{record} = model_m;

        %% 4.5 Extract Actual Compression Weights

        wf = extract_weights( ...
            @ClusterCompressA_Kendall_MI, ...
            model_f,d,K);

        wm = extract_weights( ...
            @ClusterCompressA_Kendall_MI, ...
            model_m,d,K);

        Weight_Fisher(record,:) = wf;
        Weight_MI(record,:) = wm;

        Score_Fisher(record,:) = ...
            model_f.Q_f(:).';

        Score_MI(record,:) = ...
            model_m.Q_f(:).';

        Raw_MI(record,:) = ...
            model_m.Q_raw(:).';

        Alpha_Fisher(record,:) = ...
            model_f.alpha_f(:).';

        Alpha_MI(record,:) = ...
            model_m.alpha_f(:).';

        %% 4.6 Independent Diagnostic Scores

        mu_global = mean(means,1);

        sb = sum((means-mu_global).^2,1);

        sw = max(sum(stds.^2,1),1e-12);

        Fisher_Proxy(record,:) = sb./sw;

        for f = 1:d

            Discrete_MI_Proxy(record,f) = ...
                discrete_mi(X_train(:,f),y_train);

        end

        %% 4.7 Outer-Test Evaluation

        pred = zeros(n_test,num_methods);
        prob = zeros(n_test,K,num_methods);

        feature_correct = zeros(1,d);
        feature_trueprob = zeros(1,d);
        fallback_count = zeros(1,d);

        weight_error = zeros(1,2);

        for j = 1:n_test

            x = X_test(j,:);

            CBPA = zeros(d,nF);

            %% Generate Feature-Level BPAs

            for f = 1:d

                scores = zeros(1,K);

                for k = 1:K

                    scores(k) = normpdf( ...
                        x(f),means(k,f),stds(k,f));

                end

                s = sum(scores);

                if ~isfinite(s) || s <= 1e-12

                    probs = ones(1,K)/K;

                    fallback_count(f) = ...
                        fallback_count(f)+1;

                else

                    probs = scores/s;

                end

                m = Gaussian_BPA(K,probs);

                assert(numel(m) == nF, ...
                    'Invalid BPA dimensions.');

                CBPA(f,:) = normalize_bba(m);

            end

            %% Individual Feature Classification
            %
            % Outer-test diagnostics only.
            % These results are not used for weight estimation.

            P_feature = CBPA*PPT;

            [~,pred_feature] = max(P_feature,[],2);

            feature_correct = feature_correct+ ...
                (pred_feature.' == y_test(j));

            feature_trueprob = feature_trueprob+ ...
                P_feature(:,y_test(j)).';

            %% Four Comparison Methods

            % 1. Full D-S

            B_full = CBPA;

            % 2. OOF BA + Fisher

            B_fisher = ClusterCompressA_Kendall_MI( ...
                'compress',CBPA,model_f);

            % 3. OOF BA + MI

            B_mi = ClusterCompressA_Kendall_MI( ...
                'compress',CBPA,model_m);

            % 4. Equal Weight

            B_equal = mean(CBPA,1);

            %% Verify Effective Linear Weights

            err_f = max(abs( ...
                normalize_bba(wf*CBPA)- ...
                normalize_bba(B_fisher)));

            err_m = max(abs( ...
                normalize_bba(wm*CBPA)- ...
                normalize_bba(B_mi)));

            weight_error = max( ...
                weight_error,[err_f,err_m]);

            B = {B_full,B_fisher,B_mi,B_equal};

            %% Dempster Fusion and Decision

            for m = 1:num_methods

                [pred(j,m),p] = ...
                    fuse_and_predict(B{m},K,PPT);

                prob(j,:,m) = p;

            end

        end

        %% 4.8 Store Feature Diagnostics

        Feature_Accuracy(record,:) = ...
            feature_correct/n_test;

        Feature_TrueProb(record,:) = ...
            feature_trueprob/n_test;

        UniformFallback(record,:) = ...
            fallback_count/n_test;

        Weight_Error(record,:) = weight_error;

        %% 4.9 Store Classification Results

        Y_true = zeros(n_test,K);

        Y_true(sub2ind([n_test,K], ...
            (1:n_test).',y_test)) = 1;

        for m = 1:num_methods

            P = prob(:,:,m);

            ACC(run,fold,m) = ...
                mean(pred(:,m) == y_test);

            Brier(run,fold,m) = ...
                mean(sum((P-Y_true).^2,2));

            Confidence(run,fold,m) = ...
                mean(max(P,[],2));

            Predictions(test_idx,run,m) = pred(:,m);

            BetP(test_idx,:,run,m) = P;

        end

    end

    %% Print Run-Level Results

    fprintf('Run %02d/%02d | ',run,num_runs);

    for m = 1:num_methods

        fprintf('%s: %.2f%%',method_names{m}, ...
            100*mean(ACC(run,:,m)));

        if m < num_methods
            fprintf(' | ');
        end

    end

    fprintf('\n');

end

assert(all(Predictions(:) >= 1 & ...
           Predictions(:) <= K), ...
    'Incomplete or invalid out-of-fold predictions.');

assert(all(Fold_Assignment(:) >= 1 & ...
           Fold_Assignment(:) <= Kfold), ...
    'Incomplete outer CV assignment.');

%% ================================================================
% 5. Classification Performance Summary
%% ================================================================

Run_ACC = reshape( ...
    mean(ACC,2),num_runs,num_methods)*100;

Run_Brier = reshape( ...
    mean(Brier,2),num_runs,num_methods);

Run_Confidence = reshape( ...
    mean(Confidence,2),num_runs,num_methods);

Run_BA = zeros(num_runs,num_methods);
Run_F1 = zeros(num_runs,num_methods);

%% Run-Level Balanced Accuracy and Macro-F1

for run = 1:num_runs

    for m = 1:num_methods

        yp = Predictions(:,run,m);

        C = confusionmat(y,yp,'Order',1:K);

        TP = diag(C);

        precision = TP./max(sum(C,1).',1);

        recall = TP./max(sum(C,2),1);

        f1 = 2*precision.*recall./ ...
            max(precision+recall,eps);

        Run_BA(run,m) = 100*mean(recall);

        Run_F1(run,m) = 100*mean(f1);

    end

end

%% Mean and Standard Deviation

Mean_ACC = mean(Run_ACC,1).';
Std_ACC = std(Run_ACC,0,1).';

Mean_Brier = mean(Run_Brier,1).';
Std_Brier = std(Run_Brier,0,1).';

Mean_Confidence = mean(Run_Confidence,1).';

Balanced_ACC = mean(Run_BA,1).';
Balanced_ACC_SD = std(Run_BA,0,1).';

Macro_F1 = mean(Run_F1,1).';
Macro_F1_SD = std(Run_F1,0,1).';

%% Aggregate Confusion Matrices

Confusion = cell(num_methods,1);
Confusion_Percent = cell(num_methods,1);
Class_Metrics = cell(num_methods,1);

y_all = repmat(y,num_runs,1);

for m = 1:num_methods

    yp = reshape(Predictions(:,:,m),[],1);

    C = confusionmat(y_all,yp,'Order',1:K);

    Confusion{m} = C;

    Confusion_Percent{m} = ...
        100*C./max(sum(C,2),1);

    TP = diag(C);

    Precision = TP./max(sum(C,1).',1);

    Recall = TP./max(sum(C,2),1);

    F1 = 2*Precision.*Recall./ ...
        max(Precision+Recall,eps);

    Class_Metrics{m} = table( ...
        string(classes), ...
        sum(C,2), ...
        sum(C,1).', ...
        Precision*100, ...
        Recall*100, ...
        F1*100, ...
        'VariableNames',{
        'Class'
        'TrueCount'
        'PredictedCount'
        'Precision'
        'Recall'
        'F1'
        });

end

Summary = table( ...
    string(method_names), ...
    Mean_ACC,Std_ACC, ...
    Balanced_ACC,Balanced_ACC_SD, ...
    Macro_F1,Macro_F1_SD, ...
    Mean_Brier,Std_Brier,Mean_Confidence, ...
    'VariableNames',{
    'Method'
    'Accuracy_Mean'
    'Accuracy_SD'
    'Balanced_Accuracy'
    'Balanced_Accuracy_SD'
    'Macro_F1'
    'Macro_F1_SD'
    'Brier_Score'
    'Brier_SD'
    'Mean_Confidence'
    });

%% ================================================================
% 6. Feature-Level Diagnostic Summary
%% ================================================================

mean_wf = mean(Weight_Fisher,1).';
mean_wm = mean(Weight_MI,1).';

mean_feature_acc = mean(Feature_Accuracy,1).';
mean_trueprob = mean(Feature_TrueProb,1).';

FeatureTable = table( ...
    (1:d).', ...
    string(T.Properties.VariableNames(1:d)).', ...
    mean(Alpha_Fisher,1,'omitnan').', ...
    mean(Alpha_MI,1,'omitnan').', ...
    mean(Score_Fisher,1,'omitnan').', ...
    mean(Score_MI,1,'omitnan').', ...
    mean(Fisher_Proxy,1).', ...
    mean(Discrete_MI_Proxy,1).', ...
    mean(Raw_MI,1).', ...
    mean_wf, ...
    mean_wm, ...
    mean_wm-mean_wf, ...
    std(Weight_Fisher,0,1).', ...
    std(Weight_MI,0,1).', ...
    mean_feature_acc*100, ...
    mean_trueprob, ...
    mean(SmallSigma,1).', ...
    mean(UniformFallback,1).', ...
    'VariableNames',{
    'Feature'
    'FeatureName'
    'Stored_Alpha_Fisher'
    'Stored_Alpha_MI'
    'Stored_Fisher_Score'
    'Stored_MI_Score'
    'Diagnostic_Fisher'
    'Diagnostic_Discrete_MI'
    'Raw_MI'
    'Weight_Fisher'
    'Weight_MI'
    'Weight_Difference'
    'Weight_SD_Fisher'
    'Weight_SD_MI'
    'Individual_Accuracy'
    'Mean_True_Class_Probability'
    'Mean_NearZero_Sigma_Classes'
    'Uniform_BPA_Input_Rate'
    });

%% ================================================================
% 7. Weight Concentration Analysis
%% ================================================================

W = {Weight_Fisher,Weight_MI};

Weight_Entropy = zeros(2,1);
Effective_Features = zeros(2,1);

Top1_Weight = zeros(2,1);
Top3_Weight = zeros(2,1);
Top5_Weight = zeros(2,1);

Weighted_Feature_ACC = zeros(2,1);
Weighted_TrueProb = zeros(2,1);

Weight_ACC_Correlation = zeros(2,1);

for m = 1:2

    w = W{m};

    sorted_w = sort(w,2,'descend');

    H = -sum(w.*log(max(w,realmin)),2);

    if d > 1
        Weight_Entropy(m) = mean(H/log(d));
    else
        Weight_Entropy(m) = 0;
    end

    Effective_Features(m) = ...
        mean(1./sum(w.^2,2));

    Top1_Weight(m) = ...
        mean(sorted_w(:,1));

    Top3_Weight(m) = ...
        mean(sum(sorted_w(:,1:min(3,d)),2));

    Top5_Weight(m) = ...
        mean(sum(sorted_w(:,1:min(5,d)),2));

    Weighted_Feature_ACC(m) = ...
        100*mean(sum(w.*Feature_Accuracy,2));

    Weighted_TrueProb(m) = ...
        mean(sum(w.*Feature_TrueProb,2));

    Weight_ACC_Correlation(m) = corr( ...
        mean(w,1).',mean_feature_acc, ...
        'Type','Spearman', ...
        'Rows','complete');

end

WeightSummary = table( ...
    ["Kendall + Fisher";"Kendall + MI"], ...
    Weight_Entropy, ...
    Effective_Features, ...
    Top1_Weight, ...
    Top3_Weight, ...
    Top5_Weight, ...
    Weighted_Feature_ACC, ...
    Weighted_TrueProb, ...
    Weight_ACC_Correlation, ...
    max(Weight_Error,[],1).', ...
    'VariableNames',{
    'Method'
    'Normalized_Weight_Entropy'
    'Effective_Feature_Number'
    'Top1_Weight'
    'Top3_Weight'
    'Top5_Weight'
    'Weighted_Individual_Accuracy'
    'Weighted_True_Class_Probability'
    'Weight_Accuracy_Spearman'
    'Max_Reconstruction_Error'
    });

%% ================================================================
% 8. Dataset Statistics
%% ================================================================

Feature_Min = min(X,[],1).';
Feature_Max = max(X,[],1).';
Feature_Std = std(X,0,1).';

Unique_Values = zeros(d,1);

for f = 1:d

    Unique_Values(f) = ...
        numel(unique(X(:,f)));

end

DataStatistics = table( ...
    (1:d).', ...
    Feature_Min,Feature_Max,Feature_Std, ...
    Unique_Values,Unique_Values == 1, ...
    'VariableNames',{
    'Feature'
    'Minimum'
    'Maximum'
    'Standard_Deviation'
    'Unique_Values'
    'Constant_Feature'
    });

ClassDistribution = table( ...
    string(classes), ...
    class_counts, ...
    class_counts/N*100, ...
    'VariableNames',{
    'Class'
    'SampleCount'
    'Percentage'
    });

%% ================================================================
% 9. Sample-Level Fisher-MI Disagreement
%% ================================================================

pred_f = Predictions(:,:,2);
pred_m = Predictions(:,:,3);

Fisher_Correct = ...
    pred_f == repmat(y,1,num_runs);

MI_Correct = ...
    pred_m == repmat(y,1,num_runs);

SampleDiagnosis = table( ...
    (1:N).', ...
    string(classes(y)), ...
    mean(Fisher_Correct,2)*100, ...
    mean(MI_Correct,2)*100, ...
    mean(~Fisher_Correct & MI_Correct,2)*100, ...
    mean(Fisher_Correct & ~MI_Correct,2)*100, ...
    mean(pred_f ~= pred_m,2)*100, ...
    'VariableNames',{
    'Sample'
    'TrueClass'
    'Fisher_Accuracy'
    'MI_Accuracy'
    'FisherWrong_MIcorrect'
    'FisherCorrect_MIwrong'
    'Disagreement_Rate'
    });

SampleDiagnosis = sortrows( ...
    SampleDiagnosis, ...
    'FisherWrong_MIcorrect','descend');

%% ================================================================
% 10. Export Excel Results
%
% Overwrite the original workbook.
%% ================================================================

if isfile(output_file)
    delete(output_file);
end

writetable(Summary,output_file, ...
    'Sheet','Summary');

writetable(WeightSummary,output_file, ...
    'Sheet','Weight Concentration');

writetable(FeatureTable,output_file, ...
    'Sheet','Feature Diagnosis');

writetable(DataStatistics,output_file, ...
    'Sheet','Data Statistics');

writetable(ClassDistribution,output_file, ...
    'Sheet','Class Distribution');

writetable(SampleDiagnosis,output_file, ...
    'Sheet','Sample Diagnosis');

sheet_names = {
    'FullDS'
    'Fisher'
    'MI'
    'EqualWeight'
};

for m = 1:num_methods

    %% Raw Confusion Matrix

    CT = array2table(Confusion{m}, ...
        'VariableNames', ...
        cellstr(compose("Pred_%d",1:K)));

    CT = addvars(CT,string(classes), ...
        'Before',1, ...
        'NewVariableNames','TrueClass');

    writetable(CT,output_file, ...
        'Sheet',['CM_' sheet_names{m}]);

    %% Row-Normalized Confusion Matrix

    CNT = array2table(Confusion_Percent{m}, ...
        'VariableNames', ...
        cellstr(compose("Pred_%d",1:K)));

    CNT = addvars(CNT,string(classes), ...
        'Before',1, ...
        'NewVariableNames','TrueClass');

    writetable(CNT,output_file, ...
        'Sheet',['CM_Percent_' sheet_names{m}]);

    %% Per-Class Classification Metrics

    writetable(Class_Metrics{m},output_file, ...
        'Sheet',['Metrics_' sheet_names{m}]);

end

%% 10.1 Run-Level Results

run_variable_names = {
    'Run'
    'Full_DS'
    'Kendall_Fisher'
    'Kendall_MI'
    'Equal_Weight'
};

RunTable = array2table( ...
    [(1:num_runs).',Run_ACC], ...
    'VariableNames',run_variable_names);

writetable(RunTable,output_file, ...
    'Sheet','Run Accuracy');

RunBrierTable = array2table( ...
    [(1:num_runs).',Run_Brier], ...
    'VariableNames',run_variable_names);

writetable(RunBrierTable,output_file, ...
    'Sheet','Run Brier');

RunBATable = array2table( ...
    [(1:num_runs).',Run_BA], ...
    'VariableNames',run_variable_names);

writetable(RunBATable,output_file, ...
    'Sheet','Run Balanced Accuracy');

RunF1Table = array2table( ...
    [(1:num_runs).',Run_F1], ...
    'VariableNames',run_variable_names);

writetable(RunF1Table,output_file, ...
    'Sheet','Run Macro F1');

%% 10.2 Reproducibility Information

Settings = table( ...
    [
    "Dataset"
    "Samples"
    "Features"
    "Classes"
    "Runs"
    "Outer CV"
    "Reliability CV"
    "Base seed"
    "First run seed"
    "Last run seed"
    "c_max"
    "Reliability indicator"
    "Fisher configuration"
    "MI configuration"
    "MI bins"
    "Shared OOF reliability"
    "Gaussian_BPA available"
    "Simulation mode"
    "Topology"
    "Linkage"
    "Adaptive search"
    "Fisher function"
    "MI function"
    ], ...
    [
    string(data_file)
    string(N)
    string(d)
    string(K)
    string(num_runs)
    string(Kfold)+"-fold"
    string(reliability_folds)+"-fold"
    string(base_seed)
    string(base_seed)
    string(base_seed+num_runs-1)
    string(c_max)
    "OOF Balanced Accuracy"
    "W2: OOF BA + Fisher"
    "W4: OOF BA + MI"
    "10"
    "Yes"
    string(use_gaussian_bpa)
    string(sim_mode)
    "Absolute Kendall"
    "Average"
    "No: fixed c=1"
    "Matched W2 model derived from W4"
    string(which('ClusterCompressA_Kendall_MI'))
    ], ...
    'VariableNames',{'Setting','Value'});

writetable(Settings,output_file, ...
    'Sheet','Reproducibility');

%% ================================================================
% 11. Feature Weight Comparison Figure
%
% Preserve the original two-panel structure.
% Times New Roman; no internal titles.
%% ================================================================

fig = figure( ...
    'Color','w', ...
    'Position',[100,100,1100,620]);

tiledlayout(fig,2,1, ...
    'TileSpacing','compact', ...
    'Padding','compact');

%% 11.1 Feature Weight Comparison

nexttile;

bar(1:d,[mean_wf,mean_wm],'grouped');

ylabel('Normalized Weight', ...
    'FontName','Times New Roman');

legend( ...
    {'Kendall + Fisher','Kendall + MI'}, ...
    'Location','best', ...
    'FontName','Times New Roman');

xlim([0.5,d+0.5]);

set(gca, ...
    'FontName','Times New Roman', ...
    'FontSize',12);

grid on;

%% 11.2 Individual Feature Classification Accuracy

nexttile;

bar(1:d,mean_feature_acc*100, ...
    'FaceColor',[0.45,0.45,0.45]);

hold on;

yline(100/K,'--','Uniform guessing', ...
    'FontName','Times New Roman');

xlabel('Feature Index', ...
    'FontName','Times New Roman');

ylabel('Accuracy (%)', ...
    'FontName','Times New Roman');

ylim([0,105]);
xlim([0.5,d+0.5]);

set(gca, ...
    'FontName','Times New Roman', ...
    'FontSize',12);

grid on;

if isfile(figure_file)
    delete(figure_file);
end

exportgraphics(fig,figure_file, ...
    'ContentType','vector');

%% ================================================================
% 12. Confusion Matrix Figures
%
% Figure 1: Four comparison methods, 2 x 2 layout.
% Figure 2: Fisher versus MI, 1 x 2 layout.
%
% Row-normalized percentages and identical color scale.
%% ================================================================

class_labels = cellstr(compose("Class %d",1:K));

%% 12.1 Four-Method Confusion Matrix

fig_cm = figure( ...
    'Color','w', ...
    'Position',[100,100,950,850]);

tl_all = tiledlayout(fig_cm,2,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for m = 1:num_methods

    ax = nexttile(tl_all);

    plot_confusion_matrix( ...
        ax, ...
        Confusion_Percent{m}, ...
        class_labels, ...
        sprintf('(%c) %s',char(96+m), ...
            method_names{m}));

end

%% Shared Colorbar

cb = colorbar(ax);

cb.Layout.Tile = 'east';

cb.Ticks = 0:20:100;

cb.FontName = 'Times New Roman';
cb.FontSize = 12;

cb.Label.String = 'Percentage (%)';
cb.Label.FontName = 'Times New Roman';
cb.Label.FontSize = 13;

if isfile(cm_file)
    delete(cm_file);
end

exportgraphics(fig_cm,cm_file, ...
    'ContentType','vector');

%% 12.2 Fisher versus MI Confusion Matrix

fig_fm = figure( ...
    'Color','w', ...
    'Position',[100,100,950,450]);

tl_fm = tiledlayout(fig_fm,1,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

ax1 = nexttile(tl_fm);

plot_confusion_matrix( ...
    ax1, ...
    Confusion_Percent{2}, ...
    class_labels, ...
    '(a) Kendall + Fisher');

ax2 = nexttile(tl_fm);

plot_confusion_matrix( ...
    ax2, ...
    Confusion_Percent{3}, ...
    class_labels, ...
    '(b) Kendall + MI');

cb = colorbar(ax2);

cb.Layout.Tile = 'east';

cb.Ticks = 0:20:100;

cb.FontName = 'Times New Roman';
cb.FontSize = 12;

cb.Label.String = 'Percentage (%)';
cb.Label.FontName = 'Times New Roman';
cb.Label.FontSize = 13;

if isfile(cm_fisher_mi_file)
    delete(cm_fisher_mi_file);
end

exportgraphics(fig_fm,cm_fisher_mi_file, ...
    'ContentType','vector');

%% ================================================================
% 13. Save Complete Raw Results
%
% Overwrite the original MAT file.
%% ================================================================

save(mat_file, ...
    'X','y','classes', ...
    'class_labels', ...
    'num_runs','Kfold','base_seed', ...
    'K','c_max','mode','sim_mode', ...
    'use_gaussian_bpa', ...
    'method_names', ...
    'ACC','Brier','Confidence', ...
    'Run_ACC','Run_Brier','Run_Confidence', ...
    'Run_BA','Run_F1', ...
    'reliability_folds', ...
    'inner_seed_offset', ...
    'reliability_seed_offset', ...
    'Predictions','BetP', ...
    'Fold_Assignment', ...
    'Confusion','Confusion_Percent', ...
    'Class_Metrics', ...
    'Weight_Fisher','Weight_MI', ...
    'Score_Fisher','Score_MI','Raw_MI', ...
    'Alpha_Fisher','Alpha_MI', ...
    'Fisher_Proxy','Discrete_MI_Proxy', ...
    'Feature_Accuracy','Feature_TrueProb', ...
    'SmallSigma','UniformFallback', ...
    'Gaussian_Means','Gaussian_Stds', ...
    'Models_Fisher','Models_MI', ...
    'Weight_Error', ...
    'Summary','FeatureTable', ...
    'WeightSummary','SampleDiagnosis', ...
    'DataStatistics','ClassDistribution', ...
    'Settings', ...
    '-v7.3');

%% ================================================================
% 14. Console Diagnosis Summary
%% ================================================================

fprintf('\n====================================================\n');
fprintf('Classification Performance\n');
fprintf('====================================================\n');

disp(Summary);

fprintf('\nWeight Concentration Analysis\n');

disp(WeightSummary);

%% Top Five Fisher Features

fprintf('\nTop 5 Features Selected by Fisher\n');

[~,idx_f] = sort(mean_wf,'descend');

disp(FeatureTable(idx_f(1:min(5,d)),{
    'Feature'
    'Weight_Fisher'
    'Weight_MI'
    'Individual_Accuracy'
    'Mean_NearZero_Sigma_Classes'
    'Uniform_BPA_Input_Rate'
    }));

%% Top Five MI Features

fprintf('\nTop 5 Features Selected by MI\n');

[~,idx_m] = sort(mean_wm,'descend');

disp(FeatureTable(idx_m(1:min(5,d)),{
    'Feature'
    'Weight_Fisher'
    'Weight_MI'
    'Individual_Accuracy'
    'Mean_NearZero_Sigma_Classes'
    'Uniform_BPA_Input_Rate'
    }));

%% Confusion Matrices

fprintf('\nFisher Confusion Matrix (Count):\n');

disp(Confusion{2});

fprintf('\nFisher Confusion Matrix (%%):\n');

disp(Confusion_Percent{2});

fprintf('\nMI Confusion Matrix (Count):\n');

disp(Confusion{3});

fprintf('\nMI Confusion Matrix (%%):\n');

disp(Confusion_Percent{3});

%% Performance Differences

fprintf('\nMI - Fisher Accuracy Gap: %.4f pp\n', ...
    Mean_ACC(3)-Mean_ACC(2));

fprintf('MI - Fisher Balanced Accuracy Gap: %.4f pp\n', ...
    Balanced_ACC(3)-Balanced_ACC(2));

fprintf('MI - Fisher Macro-F1 Gap: %.4f pp\n', ...
    Macro_F1(3)-Macro_F1(2));

fprintf('Fisher - MI Brier Reduction: %.6f\n', ...
    Mean_Brier(2)-Mean_Brier(3));

%% Reliability Consistency

fprintf('\nMaximum OOF Reliability Difference: %.3e\n', ...
    max(abs(Alpha_Fisher(:)-Alpha_MI(:))));

%% Compression Reconstruction Check

fprintf('Maximum Compression Reconstruction Error: %.3e\n', ...
    max(Weight_Error(:)));

if max(Weight_Error(:)) > 1e-8

    warning(['Compression reconstruction error is ' ...
             'non-negligible.']);

end

%% Output Summary

fprintf('\n====================================================\n');
fprintf('Experiment completed successfully.\n');
fprintf('====================================================\n');

fprintf('Excel results:\n%s\n\n',output_file);

fprintf('MAT results:\n%s\n\n',mat_file);

fprintf('Weight comparison figure:\n%s\n\n',figure_file);

fprintf('Four-method confusion matrices:\n%s\n\n',cm_file);

fprintf('Fisher-MI confusion matrices:\n%s\n', ...
    cm_fisher_mi_file);

fprintf('====================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% ================================================================
% 1. Construct Matched Fisher Model (W2)
%
% The model inherits the following from the final W4 model:
%
%   1. OOF Balanced Accuracy
%   2. OOF fold assignments
%   3. Gaussian parameters
%   4. Cluster partition
%
% Only the discriminability indicator is changed:
%
%   Q_f = Fisher score
%
% Joint feature weight:
%
%   W_f = (alpha_f + epsilon)*(Q_f + epsilon)
%
% epsilon = 1e-6
%% ================================================================

function model = make_fisher_model(model,means,stds)

    %% Original Fisher Score

    mu_global = mean(means,1);

    sb = sum((means-mu_global).^2,1);

    sw = max(sum(stds.^2,1),1e-12);

    Q_raw = (sb./sw).';

    %% Min-Max Normalization

    qmin = min(Q_raw);
    qmax = max(Q_raw);

    if qmax > qmin

        Q_f = (Q_raw-qmin)/(qmax-qmin);

    else

        Q_f = ones(size(Q_raw));

    end

    %% Joint W2 Feature Weights

    epsilon1 = 1e-6;

    base_w = ...
        (model.alpha_f(:)+epsilon1).* ...
        (Q_f+epsilon1);

    model.Q_raw = Q_raw;
    model.Q_f = Q_f;
    model.base_w = base_w;

    model.weight_mode = 'W2';
    model.discriminability_type = 'Fisher';

    %% Cluster-Wise Weight Normalization

    for q = 1:model.c

        idx = model.members{q};

        w = base_w(idx);

        s = sum(w);

        if ~isfinite(s) || s <= 1e-12

            w = ones(size(w))/numel(w);

        else

            w = w/s;

        end

        model.cluster_w{q} = w;

    end

    %% Update Weight Diagnostics

    info = model.weight_diagnostics;

    info.weight_mode = 'W2';

    info.Q_raw = Q_raw;

    info.Q_f = Q_f;

    info.base_w = base_w;

    wn = base_w/sum(base_w);

    info.normalized_weights = wn;

    if numel(wn) > 1

        info.weight_entropy = ...
            -sum(wn.*log(max(wn,realmin))) ...
            /log(numel(wn));

    else

        info.weight_entropy = 0;

    end

    info.effective_features = ...
        1/sum(wn.^2);

    ws = sort(wn,'descend');

    info.top1_weight = ws(1);

    info.top3_weight = ...
        sum(ws(1:min(3,numel(ws))));

    info.top5_weight = ...
        sum(ws(1:min(5,numel(ws))));

    % The Fisher model is derived from W4 rather than
    % independently trained, so no separate timing is reported.

    info.weight_time = NaN;

    model.weight_diagnostics = info;

end


%% ================================================================
% 2. Extract Actual Feature Weights
%
% Construct artificial BPAs to recover the effective weight
% of each feature from the compression function.
%% ================================================================

function w = extract_weights(method_func,model,d,K)

    nF = 2^K-1;

    B = zeros(d,nF);

    B(:,2) = 1;

    w = zeros(1,d);

    for f = 1:d

        B(f,1) = 1;
        B(f,2) = 0;

        m = method_func('compress',B,model);

        assert(size(m,1) == 1, ...
            'Weight extraction requires one cluster.');

        w(f) = m(1);

        B(f,1) = 0;
        B(f,2) = 1;

    end

    assert(all(isfinite(w)) && ...
           all(w >= -1e-10), ...
        'Invalid compression weights.');

    assert(abs(sum(w)-1) < 1e-6, ...
        'Compression weights do not sum to one.');

    w = max(w,0);

    w = w/sum(w);

end


%% ================================================================
% 3. Empirical Discrete Mutual Information
%
% Independent diagnostic indicator only.
% Actual W4 weighting uses the original 10-bin MI estimator
% implemented in ClusterCompressA_Kendall_MI.
%% ================================================================

function I = discrete_mi(x,y)

    [~,~,ix] = unique(x);

    [~,~,iy] = unique(y);

    Pxy = accumarray([ix,iy],1);

    Pxy = Pxy/sum(Pxy(:));

    Px = sum(Pxy,2);

    Py = sum(Pxy,1);

    Pind = Px*Py;

    valid = Pxy > 0 & Pind > 0;

    I = sum(Pxy(valid).* ...
        log2(Pxy(valid)./Pind(valid)));

end


%% ================================================================
% 4. Dempster Fusion and Classification
%
% Same fusion and decision procedure as the final AH-CWEC.
%% ================================================================

function [pred,betP] = fuse_and_predict(M,K,PPT)

    comb = M(1,:);

    for q = 2:size(M,1)

        comb = DS_matrix_combination( ...
            K,comb,M(q,:));

    end

    comb = normalize_bba(comb);

    betP = comb*PPT;

    [~,pred] = max(betP);

end


%% ================================================================
% 5. Pignistic Probability Transformation Matrix
%% ================================================================

function PPT = build_ppt(K)

    PPT = zeros(2^K-1,K);

    idx = 1;

    for card = 1:K

        subsets = nchoosek(1:K,card);

        for i = 1:size(subsets,1)

            PPT(idx,subsets(i,:)) = 1/card;

            idx = idx+1;

        end

    end

end


%% ================================================================
% 6. BPA Normalization
%% ================================================================

function m = normalize_bba(m)

    m = max(m(:).',0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end


%% ================================================================
% 7. Publication-Ready Confusion Matrix
%
% Input:
%   CM: Row-normalized confusion matrix (%)
%
% Features:
%   Vector-compatible rectangles
%   Fixed color scale: 0-100
%   Automatic annotation text color
%   Times New Roman
%   No internal title
%% ================================================================

function plot_confusion_matrix( ...
    ax,CM,class_labels,panel_label)

    K = size(CM,1);

    assert(size(CM,2) == K, ...
        'Confusion matrix must be square.');

    assert(numel(class_labels) == K, ...
        'Incorrect number of class labels.');

    %% White-to-Blue Sequential Colormap

    cmap = interp1( ...
        [0;0.5;1], ...
        [
        1.00,1.00,1.00
        0.52,0.73,0.90
        0.03,0.23,0.48
        ], ...
        linspace(0,1,256));

    colormap(ax,cmap);

    caxis(ax,[0,100]);

    hold(ax,'on');

    %% Draw Matrix Cells

    for i = 1:K

        for j = 1:K

            value = CM(i,j);

            color_idx = round(value/100*255)+1;

            color_idx = max(1,min(256,color_idx));

            face_color = cmap(color_idx,:);

            rectangle(ax, ...
                'Position',[j-0.5,i-0.5,1,1], ...
                'FaceColor',face_color, ...
                'EdgeColor',[0.82,0.82,0.82], ...
                'LineWidth',0.6);

            %% Adaptive Annotation Color

            luminance = dot( ...
                face_color,[0.299,0.587,0.114]);

            if luminance < 0.5

                text_color = [1,1,1];

            else

                text_color = [0,0,0];

            end

            %% Cell Annotation

            text(ax,j,i,sprintf('%.2f',value), ...
                'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', ...
                'FontName','Times New Roman', ...
                'FontSize',12, ...
                'Color',text_color);

        end

    end

    %% Axis Formatting

    xlim(ax,[0.5,K+0.5]);

    ylim(ax,[0.5,K+0.5]);

    set(ax, ...
        'YDir','reverse', ...
        'XTick',1:K, ...
        'YTick',1:K, ...
        'XTickLabel',class_labels, ...
        'YTickLabel',class_labels, ...
        'FontName','Times New Roman', ...
        'FontSize',12, ...
        'TickLength',[0,0], ...
        'LineWidth',0.8, ...
        'Box','on', ...
        'Layer','top');

    axis(ax,'square');

    ylabel(ax,'True Class', ...
        'FontName','Times New Roman', ...
        'FontSize',13);

    %% Subplot Identifier Below the X-Axis

    xlabel(ax,{
        'Predicted Class'
        panel_label
        }, ...
        'FontName','Times New Roman', ...
        'FontSize',13);

    hold(ax,'off');

end