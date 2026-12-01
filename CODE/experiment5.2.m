%% ================================================================
% main2_2.m
%
% Experiment 5.5.2: Repeated Noise Robustness Experiment
%
% Final AH-CWEC:
%   Reliability      : OOF Balanced Accuracy
%   Discriminability : Mutual Information
%   Topology         : Absolute Kendall
%   Linkage          : Average
%   Selection        : Nested CV + Coarse-to-Fine
%
% Experimental settings:
%   Datasets       : 8
%   Methods        : 6
%   Outer CV       : 20 runs x 5-fold
%   Inner CV       : 3-fold
%   Reliability CV : 3-fold
%   Corruption     : 0%, 10%, ..., 90%
%   Noise scale    : 1.0 x training feature SD
%
% Training and test data are corrupted simultaneously.
% All methods share identical partitions and perturbations.
%
% Outputs (overwrite existing files):
%   Experiment5_Noise_Robustness_Results.xlsx
%   Experiment5_Noise_Robustness_RawResults.mat
%   Noise_Robustness_Iris.pdf
%   Noise_Robustness_Iris.jpg
%
% All outputs are saved in the parent directory.
%% ================================================================

clc;
clear;
close all;

%% 1. Experimental Configuration

dataset_list = {
    'iris.xlsx'
    'seeds.xlsx'
    'wine.xlsx'
    'balance.xlsx'
    'diabetes.xlsx'
    'haberman.xlsx'
    'liver-disorders.xlsx'
    'planning.xlsx'
};

method_names = {
    'Classical D-S'
    'AH-CWEC'
    'Global Discount (Kendall)'
    'Global Discount (MI)'
    'LBBFSA'
    'Yager-NIBF'
};

num_datasets = numel(dataset_list);
num_methods = numel(method_names);

ID_DS = 1;
ID_AHCWEC = 2;
ID_GDK = 3;
ID_GDMI = 4;
ID_LBBFSA = 5;
ID_YAGER = 6;

num_runs = 20;
Kfold = 5;

base_seed = 2026;
run_seeds = base_seed+(0:num_runs-1);

corruption_ratios = (0:9)/10;
num_ratios = numel(corruption_ratios);

noise_scale = 1.0;

mode = 'default';
sim_mode = 'exact';

%% Final AH-CWEC configuration

base_opts = struct( ...
    'weight_mode','W4', ...
    'inner_folds',3, ...
    'reliability_folds',3, ...
    'max_eval_samples',250, ...
    'num_coarse_steps',12, ...
    'fine_radius',2, ...
    'inner_seed',[], ...
    'reliability_seed',[]);

inner_seed_offset = 10000;
reliability_seed_offset = 50000;

%% 2. Paths and Dependencies

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);
data_dir = code_dir;

addpath(code_dir);

excel_file = fullfile(parent_dir, ...
    'Experiment5_Noise_Robustness_Results.xlsx');

mat_file = fullfile(parent_dir, ...
    'Experiment5_Noise_Robustness_RawResults.mat');

figure_pdf = fullfile(parent_dir, ...
    'Noise_Robustness_Iris.pdf');

figure_jpg = fullfile(parent_dir, ...
    'Noise_Robustness_Iris.jpg');

required_functions = {
    'Gaussian_BPA'
    'DS_matrix_combination'
    'ClusterCompress_Nested_Weight'
    'GlobalDiscount_Kendall'
    'GlobalDiscount_MI'
    'LBBFSA'
    'Aggregation_NonIndependent_BeliefStructures'
    'signrank'
};

for i = 1:numel(required_functions)

    assert(exist(required_functions{i},'file') ~= 0, ...
        'Missing dependency: %s',required_functions{i});

end

%% 3. Result Containers

dataset_names = strings(num_datasets,1);

dataset_num_samples = zeros(num_datasets,1);
dataset_num_features = zeros(num_datasets,1);
dataset_num_classes = zeros(num_datasets,1);

% Dimensions: dataset x corruption ratio x method

summary_mean = nan(num_datasets,num_ratios,num_methods);
summary_std = nan(num_datasets,num_ratios,num_methods);

actual_corrupted_features = zeros(num_datasets,num_ratios);
actual_corruption_ratio = zeros(num_datasets,num_ratios);

all_run_accuracy = cell(num_datasets,1);
all_fold_accuracy = cell(num_datasets,1);

all_selected_c = cell(num_datasets,1);

all_fold_assignment = cell(num_datasets,1);
all_feature_order = cell(num_datasets,1);
all_perturb_seeds = cell(num_datasets,1);

fprintf('====================================================\n');
fprintf('Repeated Noise Robustness Experiment\n');
fprintf('====================================================\n');
fprintf('Datasets       : %d\n',num_datasets);
fprintf('Methods        : %d\n',num_methods);
fprintf('Outer CV       : %d runs x %d-fold\n',num_runs,Kfold);
fprintf('Inner CV       : %d-fold\n',base_opts.inner_folds);
fprintf('Reliability CV : %d-fold\n',base_opts.reliability_folds);
fprintf('Weighting      : OOF Balanced Accuracy + MI\n');
fprintf('Topology       : Kendall + Average Linkage\n');
fprintf('Noise scale    : %.2f x training feature SD\n',noise_scale);
fprintf('====================================================\n');

%% ================================================================
% 4. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    data_file = fullfile(data_dir,dataset_list{ds});

    [~,ds_name,~] = fileparts(dataset_list{ds});

    dataset_names(ds) = string(ds_name);

    %% Load dataset

    [X,y,K] = load_dataset(data_file);

    [N,d] = size(X);

    nF = 2^K-1;

    assert(all(accumarray(y,1,[K,1]) >= Kfold), ...
        'Insufficient samples for stratified CV.');

    dataset_num_samples(ds) = N;
    dataset_num_features(ds) = d;
    dataset_num_classes(ds) = K;

    PPT = build_ppt(K);

    fprintf('\n####################################################\n');
    fprintf('Dataset %d/%d: %s\n',ds,num_datasets,ds_name);
    fprintf('Samples=%d | Features=%d | Classes=%d\n',N,d,K);
    fprintf('####################################################\n');

    %% Actual number of corrupted features
    %
    % Preserve ceil(ratio*d) from the original experiment.
    % A small tolerance avoids floating-point rounding artifacts.

    corrupted_counts = min(d, ...
        ceil(corruption_ratios*d-1e-12));

    actual_corrupted_features(ds,:) = corrupted_counts;

    actual_corruption_ratio(ds,:) = corrupted_counts/d;

    fprintf('Corrupted feature counts: ');
    fprintf('%d ',corrupted_counts);
    fprintf('\n');

    %% Result containers
    %
    % Dimensions:
    %   ratio x run x fold x method

    fold_accuracy = nan( ...
        num_ratios,num_runs,Kfold,num_methods);

    run_accuracy = nan( ...
        num_ratios,num_runs,num_methods);

    selected_c = nan(num_ratios,num_runs,Kfold);

    FoldAssignment = zeros(N,num_runs);

    FeatureOrder = zeros(num_runs,d);

    PerturbSeeds = zeros(num_runs,1);

    %% ============================================================
    % 5. Repeated Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        %% Shared outer CV partition

        rng(run_seeds(run),'twister');

        cv = cvpartition(y,'KFold',Kfold);

        %% Shared noise realization
        %
        % Preserve the original deterministic perturbation seed.
        %
        % A single feature ordering ensures nested corruption:
        % S_10% subset S_20% subset ... subset S_90%.

        perturb_seed = ...
            base_seed+ds*100000+run*100;

        rng(perturb_seed,'twister');

        feature_order = randperm(d);

        epsilon_matrix = randn(N,d);

        FeatureOrder(run,:) = feature_order;
        PerturbSeeds(run) = perturb_seed;

        %% Outer CV

        for fold = 1:Kfold

            train_idx = training(cv,fold);
            test_idx = test(cv,fold);

            assert(~any(train_idx & test_idx));

            FoldAssignment(test_idx,run) = fold;

            y_train = y(train_idx);
            y_test = y(test_idx);

            %% Noise scale estimated from clean training data only

            feature_sigma = std(X(train_idx,:),0,1);

            feature_sigma( ...
                ~isfinite(feature_sigma) | ...
                feature_sigma <= 1e-12) = 1;

            scaled_noise = epsilon_matrix.* ...
                (noise_scale*feature_sigma);

            %% Seeds consistent with previous AH-CWEC experiments
            %
            % All corruption levels share the same inner CV
            % and reliability CV seeds within an outer fold.

            opts = base_opts;

            opts.inner_seed = ...
                base_seed+inner_seed_offset+ ...
                (run-1)*Kfold+fold;

            opts.reliability_seed = ...
                opts.inner_seed+reliability_seed_offset;

            %% ====================================================
            % 6. Corruption Ratio Loop
            %% ====================================================

            for r = 1:num_ratios

                n_corrupted = corrupted_counts(r);

                corrupted_indices = ...
                    feature_order(1:n_corrupted);

                %% Construct corrupted data
                %
                % The same noise is retained for a feature
                % once it has been selected for corruption.

                X_noisy = X;

                X_noisy(:,corrupted_indices) = ...
                    X(:,corrupted_indices)+ ...
                    scaled_noise(:,corrupted_indices);

                X_train = X_noisy(train_idx,:);
                X_test = X_noisy(test_idx,:);

                n_test = size(X_test,1);

                %% Gaussian parameters from noisy training data

                [means,stds] = ...
                    estimate_gaussian(X_train,y_train,K);

                %% Shared test BPAs

                CBPA_test = generate_bpas( ...
                    X_test,means,stds,K);

                %% ================================================
                % 7. Train Comparison Models
                %% ================================================

                %% 7.1 Final adaptive AH-CWEC

                model_ours = ClusterCompress_Nested_Weight( ...
                    'train', ...
                    X_train,y_train,means,stds,K, ...
                    mode,'auto',sim_mode,opts);

                assert(strcmp(model_ours.weight_mode,'W4'), ...
                    'The final W4 model is required.');

                assert(strcmpi( ...
                    model_ours.linkage_method,'average'), ...
                    'Average linkage is required.');

                assert(strcmpi( ...
                    model_ours.correlation_type,'Kendall'), ...
                    'Kendall topology is required.');

                assert(max(abs( ...
                    model_ours.alpha_f(:)- ...
                    model_ours.oof_balanced_accuracy(:))) ...
                    <= 1e-12, ...
                    'Incorrect reliability indicator.');

                selected_c(r,run,fold) = ...
                    model_ours.selected_c;

                %% 7.2 Global discounting

                dummy_BPA = zeros(d,nF);

                [~,alpha_Kendall,~] = ...
                    GlobalDiscount_Kendall( ...
                    X_train,dummy_BPA);

                alpha_Kendall( ...
                    ~isfinite(alpha_Kendall)) = 1;

                [~,alpha_MI,~] = ...
                    GlobalDiscount_MI( ...
                    X_train,dummy_BPA);

                alpha_MI(~isfinite(alpha_MI)) = 1;

                %% 7.3 LBBFSA
                %
                % A deterministic seed is used for possible
                % stochastic operations in LBBFSA.

                rng(base_seed+200000+ ...
                    ds*10000+run*100+fold,'twister');

                model_lbbfsa = LBBFSA( ...
                    'train',X_train,y_train);

                %% 7.4 Yager-NIBF
                %
                % Preserve the original Kendall-based
                % non-independence matrix.

                R = corr(X_train, ...
                    'Type','Kendall', ...
                    'Rows','pairwise');

                R(~isfinite(R)) = 0;

                R = max(-1,min(1,R));

                R(1:d+1:end) = 1;

                lambda_matrix = 1-abs(R);

                %% ================================================
                % 8. Independent Outer-Test Evaluation
                %% ================================================

                predictions = zeros(n_test,num_methods);

                for j = 1:n_test

                    CBPA = CBPA_test{j};

                    %% Method 1: Classical D-S

                    predictions(j,ID_DS) = ...
                        fuse_and_predict(CBPA,K,PPT);

                    %% Method 2: Final AH-CWEC

                    B_ours = ClusterCompress_Nested_Weight( ...
                        'compress',CBPA,model_ours);

                    predictions(j,ID_AHCWEC) = ...
                        fuse_and_predict(B_ours,K,PPT);

                    %% Method 3: Global Discount (Kendall)

                    m_k = GlobalDiscount_Kendall( ...
                        alpha_Kendall,CBPA);

                    predictions(j,ID_GDK) = ...
                        classify_bpa(m_k,PPT);

                    %% Method 4: Global Discount (MI)

                    m_mi = GlobalDiscount_MI( ...
                        alpha_MI,CBPA);

                    predictions(j,ID_GDMI) = ...
                        classify_bpa(m_mi,PPT);

                    %% Method 5: LBBFSA

                    B_selected = LBBFSA( ...
                        'select',CBPA,model_lbbfsa);

                    if isempty(B_selected)

                        % Preserve the original random fallback.
                        predictions(j,ID_LBBFSA) = randi(K);

                    else

                        predictions(j,ID_LBBFSA) = ...
                            fuse_and_predict(B_selected,K,PPT);

                    end

                    %% Method 6: Yager-NIBF

                    [m_yager,~,~,~] = ...
                        Aggregation_NonIndependent_BeliefStructures( ...
                        CBPA,lambda_matrix);

                    predictions(j,ID_YAGER) = ...
                        classify_bpa(m_yager,PPT);

                end

                %% Store fold-level classification accuracy

                acc = mean(predictions == y_test,1);

                fold_accuracy(r,run,fold,:) = ...
                    reshape(acc,1,1,1,num_methods);

            end

        end

        %% Average five folds for each repeated run

        run_accuracy(:,run,:) = reshape( ...
            mean(fold_accuracy(:,run,:,:),3), ...
            num_ratios,1,num_methods);

        fprintf(['[%s] Run %02d/%02d | ' ...
                 'AH-CWEC (0%%)=%.2f%% | ' ...
                 'AH-CWEC (90%%)=%.2f%%\n'], ...
            ds_name,run,num_runs, ...
            100*run_accuracy(1,run,ID_AHCWEC), ...
            100*run_accuracy(end,run,ID_AHCWEC));

    end

    %% ============================================================
    % 9. Dataset-Level Results
    %% ============================================================

    assert(all(isfinite(fold_accuracy(:))), ...
        'Incomplete classification results.');

    assert(all(FoldAssignment(:) > 0), ...
        'Incomplete outer CV partition.');

    summary_mean(ds,:,:) = reshape( ...
        100*mean(run_accuracy,2), ...
        1,num_ratios,num_methods);

    summary_std(ds,:,:) = reshape( ...
        100*std(run_accuracy,0,2), ...
        1,num_ratios,num_methods);

    all_run_accuracy{ds} = run_accuracy;

    all_fold_accuracy{ds} = fold_accuracy;

    all_selected_c{ds} = selected_c;

    all_fold_assignment{ds} = FoldAssignment;

    all_feature_order{ds} = FeatureOrder;

    all_perturb_seeds{ds} = PerturbSeeds;

    %% Console summary

    fprintf('\n%s: Accuracy under noise corruption\n',ds_name);

    for m = 1:num_methods

        clean_acc = summary_mean(ds,1,m);

        noisy_acc = summary_mean(ds,end,m);

        fprintf(['%-27s | Clean=%.2f%% | ' ...
                 '90%%=%.2f%% | Drop=%.2f pp\n'], ...
            method_names{m}, ...
            clean_acc,noisy_acc,clean_acc-noisy_acc);

    end

end

%% ================================================================
% 10. Main Summary Table
%
% Preserve the original Excel structure.
%% ================================================================

summary_rows = cell( ...
    num_datasets*num_methods,num_ratios+3);

numeric_rows = cell( ...
    num_datasets*num_methods*num_ratios,7);

row_summary = 0;
row_numeric = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        row_summary = row_summary+1;

        summary_rows(row_summary,1:2) = {
            char(dataset_names(ds)),method_names{m}
        };

        for r = 1:num_ratios

            mu = summary_mean(ds,r,m);

            sd = summary_std(ds,r,m);

            summary_rows{row_summary,r+2} = ...
                sprintf('%.2f +/- %.2f',mu,sd);

            row_numeric = row_numeric+1;

            numeric_rows(row_numeric,:) = {
                char(dataset_names(ds)), ...
                method_names{m}, ...
                100*corruption_ratios(r), ...
                actual_corrupted_features(ds,r), ...
                100*actual_corruption_ratio(ds,r), ...
                mu,sd
            };

        end

        summary_rows{row_summary,end} = ...
            summary_mean(ds,1,m)- ...
            summary_mean(ds,end,m);

    end

end

summary_variable_names = {'Dataset','Method'};

for r = 1:num_ratios

    summary_variable_names{end+1} = sprintf( ...
        'Corruption_%d_pct_MeanPlusMinusSD', ...
        round(100*corruption_ratios(r)));

end

summary_variable_names{end+1} = ...
    'DeltaAcc_0_minus_90_Percent';

SummaryTable = cell2table(summary_rows, ...
    'VariableNames',summary_variable_names);

NumericSummaryTable = cell2table(numeric_rows, ...
    'VariableNames',{
    'Dataset'
    'Method'
    'Nominal_Corruption_Percent'
    'Number_of_Corrupted_Features'
    'Actual_Corruption_Percent'
    'Mean_Accuracy_Percent'
    'Std_Accuracy_Percent'
    });

%% ================================================================
% 11. Run-Level Results
%% ================================================================

run_rows = cell( ...
    num_datasets*num_runs*num_ratios*num_methods,7);

row = 0;

for ds = 1:num_datasets

    R = all_run_accuracy{ds};

    for run = 1:num_runs

        for r = 1:num_ratios

            for m = 1:num_methods

                row = row+1;

                run_rows(row,:) = {
                    char(dataset_names(ds)), ...
                    run, ...
                    run_seeds(run), ...
                    method_names{m}, ...
                    100*corruption_ratios(r), ...
                    actual_corrupted_features(ds,r), ...
                    100*R(r,run,m)
                };

            end

        end

    end

end

RunLevelTable = cell2table(run_rows, ...
    'VariableNames',{
    'Dataset'
    'Run'
    'Seed'
    'Method'
    'Corruption_Percent'
    'Number_of_Corrupted_Features'
    'Run_Level_Accuracy_Percent'
    });

%% ================================================================
% 12. Statistical Tests at 90% Corruption
%
% Paired Wilcoxon signed-rank test.
% Holm correction across five comparisons within each dataset.
%
% Each paired observation is one complete repeated CV run.
% Results describe robustness under repeated perturbations
% of the same dataset, rather than independent datasets.
%% ================================================================

baseline_ids = [
    ID_DS
    ID_GDK
    ID_GDMI
    ID_LBBFSA
    ID_YAGER
];

n_baselines = numel(baseline_ids);

statistics_rows = cell( ...
    num_datasets*n_baselines,12);

row = 0;

for ds = 1:num_datasets

    R = all_run_accuracy{ds};

    ours = reshape( ...
        R(end,:,ID_AHCWEC),[],1);

    raw_p = nan(n_baselines,1);

    mean_diff = zeros(n_baselines,1);

    wins = zeros(n_baselines,1);
    ties = zeros(n_baselines,1);
    losses = zeros(n_baselines,1);

    for b = 1:n_baselines

        baseline = reshape( ...
            R(end,:,baseline_ids(b)),[],1);

        delta = ours-baseline;

        delta(abs(delta) <= 1e-12) = 0;

        mean_diff(b) = 100*mean(delta);

        wins(b) = sum(delta > 0);
        ties(b) = sum(delta == 0);
        losses(b) = sum(delta < 0);

        if all(delta == 0)

            raw_p(b) = 1;

        else

            raw_p(b) = signrank( ...
                delta,0, ...
                'method','exact', ...
                'tail','both');

        end

    end

    adjusted_p = holm_adjust_pvalues(raw_p);

    for b = 1:n_baselines

        row = row+1;

        statistics_rows(row,:) = {
            char(dataset_names(ds)), ...
            90, ...
            method_names{ID_AHCWEC}, ...
            method_names{baseline_ids(b)}, ...
            mean_diff(b), ...
            wins(b), ...
            ties(b), ...
            losses(b), ...
            raw_p(b), ...
            adjusted_p(b), ...
            adjusted_p(b) < 0.05, ...
            'Available'
        };

    end

end

StatisticsTable = cell2table(statistics_rows, ...
    'VariableNames',{
    'Dataset'
    'Corruption_Percent'
    'Method_A'
    'Method_B'
    'Mean_Accuracy_Difference_A_minus_B_Percent'
    'Wins'
    'Ties'
    'Losses'
    'Wilcoxon_p'
    'Holm_Adjusted_p'
    'Significant'
    'Status'
    });

%% ================================================================
% 13. Dataset Configuration
%% ================================================================

DatasetConfigTable = table( ...
    dataset_names, ...
    string(dataset_list), ...
    dataset_num_samples, ...
    dataset_num_features, ...
    dataset_num_classes, ...
    'VariableNames',{
    'Dataset'
    'File'
    'Samples'
    'Features'
    'Classes'
    });

%% 13.1 AH-CWEC selected cluster numbers

cluster_rows = cell(num_datasets*num_ratios,5);

row = 0;

for ds = 1:num_datasets

    C = all_selected_c{ds};

    d = dataset_num_features(ds);

    for r = 1:num_ratios

        row = row+1;

        values = reshape(C(r,:,:),[],1);

        cluster_rows(row,:) = {
            char(dataset_names(ds)), ...
            100*corruption_ratios(r), ...
            mean(values), ...
            std(values), ...
            100*(1-mean(values)/d)
        };

    end

end

ClusterTable = cell2table(cluster_rows, ...
    'VariableNames',{
    'Dataset'
    'Corruption_Percent'
    'Mean_Selected_c'
    'Std_Selected_c'
    'Compression_Percent'
    });

%% ================================================================
% 14. Experimental Notes
%% ================================================================

NotesTable = table( ...
    [
    "Noise model"
    "Noise strength"
    "Noise setting"
    "Repeated experiments"
    "CV sharing"
    "Nested corruption"
    "Noise realization"
    "Statistical unit"
    "Low-dimensional ratios"
    "Statistical comparison"
    "AH-CWEC reliability"
    "AH-CWEC selection"
    ], ...
    [
    "x_noisy = x + noise_scale*sigma_j*epsilon"
    "sigma_j is estimated from clean outer-training data only."
    "Both training and test data are corrupted."
    "20 repeated five-fold cross-validation runs."
    "All methods and corruption ratios share outer partitions."
    "Corrupted feature subsets are nested across ratios."
    "The same Gaussian realization is retained across ratios."
    "Five folds are averaged before computing run-level statistics."
    "Positive ratios use ceil(ratio*d); actual ratios are reported."
    "Paired Wilcoxon-Holm tests at 90% nominal corruption."
    "OOF Balanced Accuracy estimated within fitting subsets."
    "Nested CV with independent inner-fold fitting."
    ], ...
    'VariableNames',{'Item','Note'});

ReproducibilityTable = table( ...
    [
    "Number of datasets"
    "Number of methods"
    "Repeated runs"
    "Outer CV"
    "Inner CV"
    "Reliability CV"
    "Base seed"
    "First run seed"
    "Last run seed"
    "Noise scale"
    "Corruption ratios"
    "Perturbation distribution"
    "Reliability indicator"
    "Discriminability indicator"
    "Weight configuration"
    "Topology"
    "Linkage"
    "Coarse anchors"
    "Fine radius"
    "Maximum inner evaluation samples"
    "Inner seed offset"
    "Reliability seed offset"
    "AH-CWEC function"
    ], ...
    [
    string(num_datasets)
    string(num_methods)
    string(num_runs)
    string(Kfold)+"-fold"
    string(base_opts.inner_folds)+"-fold"
    string(base_opts.reliability_folds)+"-fold"
    string(base_seed)
    string(run_seeds(1))
    string(run_seeds(end))
    string(noise_scale)
    strjoin(string(100*corruption_ratios),', ')+"%"
    "epsilon ~ N(0,1)"
    "OOF Balanced Accuracy"
    "Mutual Information"
    "W4"
    "Absolute Kendall"
    "Average"
    string(base_opts.num_coarse_steps)
    string(base_opts.fine_radius)
    string(base_opts.max_eval_samples)
    string(inner_seed_offset)
    string(reliability_seed_offset)
    string(which('ClusterCompress_Nested_Weight'))
    ], ...
    'VariableNames',{'Setting','Value'});

%% ================================================================
% 15. Export Excel Results
%
% Overwrite the original workbook.
%% ================================================================

if isfile(excel_file)
    delete(excel_file);
end

result_tables = {
    SummaryTable,          'Summary';
    NumericSummaryTable,   'Summary Numeric';
    RunLevelTable,         'Run Level';
    StatisticsTable,       'Statistics 90pct';
    DatasetConfigTable,    'Dataset Config';
    NotesTable,            'Notes';
    ReproducibilityTable,  'Reproducibility';
    ClusterTable,          'Selected Clusters'
};

for i = 1:size(result_tables,1)

    writetable( ...
        result_tables{i,1},excel_file, ...
        'Sheet',result_tables{i,2});

end

%% ================================================================
% 16. Save Raw MATLAB Results
%
% Overwrite the original MAT file.
%% ================================================================

save(mat_file, ...
    'dataset_list','dataset_names', ...
    'dataset_num_samples', ...
    'dataset_num_features', ...
    'dataset_num_classes', ...
    'method_names', ...
    'num_runs','Kfold', ...
    'base_seed','run_seeds', ...
    'base_opts', ...
    'inner_seed_offset', ...
    'reliability_seed_offset', ...
    'corruption_ratios','noise_scale', ...
    'actual_corrupted_features', ...
    'actual_corruption_ratio', ...
    'all_run_accuracy', ...
    'all_fold_accuracy', ...
    'all_selected_c', ...
    'all_fold_assignment', ...
    'all_feature_order', ...
    'all_perturb_seeds', ...
    'summary_mean','summary_std', ...
    'SummaryTable', ...
    'NumericSummaryTable', ...
    'RunLevelTable', ...
    'StatisticsTable', ...
    'ClusterTable', ...
    'DatasetConfigTable', ...
    'ReproducibilityTable', ...
    'NotesTable');

%% ================================================================
% 17. Original Iris Robustness Figure
%
% Mean +/- SD across 20 repeated runs.
% Times New Roman.
% No internal title.
%% ================================================================

iris_idx = find(strcmpi(dataset_names,'iris'),1);

if ~isempty(iris_idx)

    fig = figure( ...
        'Color','w', ...
        'Position',[150,150,900,650]);

    hold on;

    colors = lines(num_methods);

    markers = {'o','*','^','s','d','p'};

    h = gobjects(num_methods,1);

    x_axis = 100*corruption_ratios;

    for m = 1:num_methods

        mu = reshape( ...
            summary_mean(iris_idx,:,m),1,[]);

        sd = reshape( ...
            summary_std(iris_idx,:,m),1,[]);

        h(m) = errorbar( ...
            x_axis,mu,sd, ...
            'LineWidth',1.6, ...
            'Marker',markers{m}, ...
            'MarkerSize',7, ...
            'Color',colors(m,:), ...
            'CapSize',4);

        if m == ID_AHCWEC

            h(m).LineWidth = 2.5;

            h(m).MarkerSize = 9;

        end

    end

    grid on;
    box on;

    set(gca, ...
        'FontName','Times New Roman', ...
        'FontSize',12, ...
        'LineWidth',1.1, ...
        'TickDir','in', ...
        'GridAlpha',0.15);

    xlabel('Ratio of Corrupted Features (%)', ...
        'FontName','Times New Roman', ...
        'FontSize',14);

    ylabel('Classification Accuracy (%)', ...
        'FontName','Times New Roman', ...
        'FontSize',14);

    legend(h,method_names, ...
        'Location','best', ...
        'FontName','Times New Roman', ...
        'FontSize',10, ...
        'Box','off');

    xticks(x_axis);

    xlim([0,90]);

    %% Overwrite previous figures

    if isfile(figure_pdf)
        delete(figure_pdf);
    end

    if isfile(figure_jpg)
        delete(figure_jpg);
    end

    exportgraphics(fig,figure_pdf, ...
        'ContentType','vector');

    exportgraphics(fig,figure_jpg, ...
        'Resolution',300);

end

%% ================================================================
% 18. Final Console Summary
%% ================================================================

fprintf('\n====================================================\n');
fprintf('NOISE ROBUSTNESS EXPERIMENT COMPLETED\n');
fprintf('====================================================\n');

%% Average performance across all eight datasets

mean_clean = reshape( ...
    mean(summary_mean(:,1,:),1),[],1);

mean_noisy = reshape( ...
    mean(summary_mean(:,end,:),1),[],1);

mean_drop = mean_clean-mean_noisy;

OverallSummary = table( ...
    string(method_names), ...
    mean_clean,mean_noisy,mean_drop, ...
    'VariableNames',{
    'Method'
    'Clean_Accuracy'
    'Accuracy_90pct'
    'Accuracy_Drop_pp'
    });

disp(OverallSummary);

fprintf('\nStatistical comparisons at 90%% corruption:\n');

disp(StatisticsTable);

fprintf('\nExcel results:\n%s\n',excel_file);

fprintf('\nRaw MATLAB results:\n%s\n',mat_file);

fprintf('\nIris PDF:\n%s\n',figure_pdf);

fprintf('\nIris JPG:\n%s\n',figure_jpg);

fprintf('====================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Dataset Loading

function [X,y,K] = load_dataset(filename)

    assert(isfile(filename), ...
        'Dataset not found: %s',filename);

    T = readtable(filename);

    [N,n_cols] = size(T);

    d = n_cols-1;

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

    assert(~any(isundefined(y_cat)), ...
        'Dataset contains missing class labels.');

    classes = categories(y_cat);

    K = numel(classes);

    y = double(y_cat);

    y = y(:);

end


%% 2. Gaussian Parameter Estimation

function [means,stds] = estimate_gaussian(X,y,K)

    d = size(X,2);

    means = zeros(K,d);

    stds = zeros(K,d);

    for k = 1:K

        Xk = X(y == k,:);

        assert(~isempty(Xk), ...
            'Missing class in training data.');

        means(k,:) = mean(Xk,1);

        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | ...
        stds <= 1e-12) = 1e-10;

end


%% 3. Generate Feature-Level BPAs

function CBPA_set = generate_bpas(X,means,stds,K)

    [N,d] = size(X);

    nF = 2^K-1;

    CBPA_set = cell(N,1);

    for i = 1:N

        CBPA = zeros(d,nF);

        for f = 1:d

            scores = zeros(1,K);

            for k = 1:K

                scores(k) = normpdf( ...
                    X(i,f),means(k,f),stds(k,f));

            end

            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12

                probs = ones(1,K)/K;

            else

                probs = scores/s;

            end

            m = Gaussian_BPA(K,probs);

            assert(numel(m) == nF, ...
                'Invalid BPA dimensions.');

            CBPA(f,:) = normalize_bba(m);

        end

        CBPA_set{i} = CBPA;

    end

end


%% 4. Dempster Fusion and Classification

function pred = fuse_and_predict(M,K,PPT)

    assert(~isempty(M),'Empty BPA matrix.');

    m = M(1,:);

    for q = 2:size(M,1)

        m = DS_matrix_combination(K,m,M(q,:));

    end

    pred = classify_bpa(m,PPT);

end


%% 5. Classification from Fused BPA

function pred = classify_bpa(m,PPT)

    m = normalize_bba(m);

    assert(numel(m) == size(PPT,1), ...
        'Invalid fused BPA dimensions.');

    betP = m*PPT;

    [~,pred] = max(betP);

end


%% 6. BPA Normalization

function m = normalize_bba(m)

    m = max(m(:).',0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end


%% 7. Pignistic Probability Transformation Matrix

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


%% 8. Holm Multiple-Comparison Correction

function adjusted_p = holm_adjust_pvalues(raw_p)

    adjusted_p = nan(size(raw_p));

    valid = find(isfinite(raw_p));

    if isempty(valid)
        return;
    end

    [p_sorted,order] = sort(raw_p(valid));

    M = numel(p_sorted);

    h = zeros(M,1);

    for i = 1:M

        h(i) = min(1,(M-i+1)*p_sorted(i));

        if i > 1

            h(i) = max(h(i),h(i-1));

        end

    end

    adjusted_p(valid(order)) = h;

end