%% ================================================================
% main2_1.m
%
% Experiment 5.5.1:
% Controlled Redundancy Injection Robustness Experiment
%
% Target selection:
%   Min-Delta: feature with minimum D-S validation accuracy change
%   Max-Delta: feature with maximum D-S validation accuracy change
%
% Final AH-CWEC:
%   OOF Balanced Accuracy + MI
%   Absolute Kendall + Average Linkage
%   Nested CV + Coarse-to-Fine Search
%
% Protocol:
%   Outer CV:       20 runs x 5-fold
%   Inner CV:       3-fold
%   Reliability CV: 3-fold
%   Target selection CV: 3-fold
%
% Outputs overwrite the original files.
%
% MATLAB execution has not been independently verified.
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

target_names = {
    'Min-Delta'
    'Max-Delta'
};

num_datasets = numel(dataset_list);
num_methods = numel(method_names);
num_targets = 2;

num_runs = 20;
Kfold = 5;

base_seed = 2026;
run_seeds = base_seed+(0:num_runs-1);

injection_levels = [0,2,4,6,8,10];
noise_levels = [0,0.1,0.2];

num_levels = numel(injection_levels);
num_noise = numel(noise_levels);

max_injections = max(injection_levels);

% Select targets according to the effect of injecting 10 exact copies.
selection_copies = max_injections;
selection_folds = 3;

mode = 'default';
sim_mode = 'exact';

ID_DS = 1;
ID_AHCWEC = 2;

%% Final AH-CWEC parameters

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

% Preserve all original output filenames.

excel_file = fullfile(parent_dir, ...
    'Experiment5_Redundancy_Robustness_Results.xlsx');

mat_file = fullfile(parent_dir, ...
    'Experiment5_Redundancy_Robustness_RawResults.mat');

figure_pdf = fullfile(parent_dir, ...
    'Redundancy_Robustness_Iris.pdf');

figure_jpg = fullfile(parent_dir, ...
    'Redundancy_Robustness_Iris.jpg');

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
        'Missing dependency: %s.m',required_functions{i});

end

%% 3. Result Containers
%
% Summary dimensions:
% dataset x target x noise x injection level x method

summary_mean = nan(num_datasets,num_targets, ...
    num_noise,num_levels,num_methods);

summary_std = nan(size(summary_mean));

summary_brier = nan(size(summary_mean));
summary_brier_std = nan(size(summary_mean));

dataset_names = strings(num_datasets,1);
dataset_info = zeros(num_datasets,3);

all_fold_accuracy = cell(num_datasets,1);
all_run_accuracy = cell(num_datasets,1);

all_fold_brier = cell(num_datasets,1);
all_run_brier = cell(num_datasets,1);

all_selected_targets = cell(num_datasets,1);
all_selection_delta = cell(num_datasets,1);
all_feature_deltas = cell(num_datasets,1);

all_selected_c = cell(num_datasets,1);
all_fold_assignment = cell(num_datasets,1);

all_runtime = cell(num_datasets,1);

SummaryTable = table();
NumericTable = table();
TargetSelectionTable = table();
RobustnessTable = table();
StatisticsTable = table();
ClusterTable = table();
RunLevelTable = table();

fprintf('====================================================\n');
fprintf('Controlled Redundancy Injection Experiment\n');
fprintf('====================================================\n');
fprintf('Datasets       : %d\n',num_datasets);
fprintf('Methods        : %d\n',num_methods);
fprintf('Outer CV       : %d runs x %d-fold\n',num_runs,Kfold);
fprintf('Inner CV       : %d-fold\n',base_opts.inner_folds);
fprintf('Reliability CV : %d-fold\n',base_opts.reliability_folds);
fprintf('Targets/fold   : %d\n',num_targets);
fprintf('Weighting      : OOF Balanced Accuracy + MI\n');
fprintf('Topology       : Absolute Kendall + Average\n');
fprintf('====================================================\n');

experiment_timer = tic;

%% ================================================================
% 4. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    data_file = fullfile(data_dir,dataset_list{ds});

    [~,dataset_name,~] = fileparts(dataset_list{ds});

    dataset_names(ds) = string(dataset_name);

    [X,y,K] = load_dataset(data_file);

    [N,d] = size(X);

    assert(d >= 2, ...
        'At least two original features are required.');

    assert(all(accumarray(y,1,[K,1]) >= Kfold), ...
        'Insufficient samples for outer CV.');

    dataset_info(ds,:) = [N,d,K];

    PPT = build_ppt(K);

    fprintf('\n####################################################\n');
    fprintf('Dataset %d/%d: %s\n',ds,num_datasets,dataset_name);
    fprintf('Samples=%d | Features=%d | Classes=%d\n',N,d,K);
    fprintf('####################################################\n');

    %% Fold-level result dimensions:
    %
    % target x noise x injection x run x fold x method

    ACC = nan(num_targets,num_noise,num_levels, ...
        num_runs,Kfold,num_methods);

    BRIER = nan(size(ACC));

    SELECTED_C = nan(num_targets,num_noise,num_levels, ...
        num_runs,Kfold);

    % Target selection records

    SelectedTargets = zeros(num_runs,Kfold,num_targets);
    SelectionDelta = nan(num_runs,Kfold,num_targets);

    FeatureDeltas = nan(num_runs,Kfold,d);

    FoldAssignment = zeros(N,num_runs);

    Runtime = zeros(num_runs,Kfold);

    %% ============================================================
    % 5. Repeated Outer Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        rng(run_seeds(run),'twister');

        cv = cvpartition(y,'KFold',Kfold);

        for fold = 1:Kfold

            fold_timer = tic;

            %% 5.1 Independent outer training and test sets

            tr = find(training(cv,fold));
            te = find(test(cv,fold));

            assert(isempty(intersect(tr,te)));
            assert(numel(union(tr,te)) == N);

            Xtr = X(tr,:);
            ytr = y(tr);

            Xte = X(te,:);
            yte = y(te);

            FoldAssignment(te,run) = fold;

            %% 5.2 Shared AH-CWEC seeds

            opts = base_opts;

            opts.inner_seed = ...
                base_seed+inner_seed_offset+ ...
                (run-1)*Kfold+fold;

            opts.reliability_seed = ...
                opts.inner_seed+reliability_seed_offset;

            %% ====================================================
            % 6. Select Two Target Features
            %
            % Only use outer-training data.
            %
            % For every original feature:
            %   Delta = ACC_DS(10 exact copies) - ACC_DS(clean)
            %
            % Select two distinct features with minimum and maximum
            % validation accuracy changes.
            %
            % The outer-test labels are not used here.
            %% ====================================================

            [targets,delta,selection_info] = ...
                select_target_features( ...
                Xtr,ytr,K,PPT, ...
                selection_copies,selection_folds, ...
                opts.inner_seed);

            SelectedTargets(run,fold,:) = ...
                reshape(targets,1,1,num_targets);

            SelectionDelta(run,fold,:) = ...
                reshape(delta(targets),1,1,num_targets);

            FeatureDeltas(run,fold,:) = ...
                reshape(delta,1,1,d);

            %% Target selection audit

            assert(targets(1) ~= targets(2), ...
                'Target features must be distinct.');

            for l = 1:selection_info.folds

                a = selection_info.train_indices{l};
                b = selection_info.val_indices{l};

                assert(isempty(intersect(a,b)));

                assert(isempty(intersect(tr([a;b]),te)), ...
                    'Outer-test data entered target selection.');

            end

            %% ====================================================
            % 7. Clean-Data Baseline
            %
            % IMPORTANT:
            % n=0 is evaluated only once per outer fold.
            % Its results are reused for both targets and all lambdas.
            %% ====================================================

            method_seed = base_seed+200000+ ...
                ds*10000+(run-1)*Kfold+fold;

            [acc_clean,brier_clean,c_clean] = ...
                evaluate_all_methods( ...
                Xtr,ytr,Xte,yte,K,PPT, ...
                mode,sim_mode,opts,method_seed);

            for target_idx = 1:num_targets

                for noise_idx = 1:num_noise

                    ACC(target_idx,noise_idx,1,run,fold,:) = ...
                        reshape(acc_clean,1,1,1,1,1,num_methods);

                    BRIER(target_idx,noise_idx,1,run,fold,:) = ...
                        reshape(brier_clean,1,1,1,1,1,num_methods);

                    SELECTED_C(target_idx,noise_idx,1,run,fold) = ...
                        c_clean;

                end

            end

            %% ====================================================
            % 8. Redundancy Injection
            %
            % Each target is evaluated separately.
            %
            % x_red = x_target + lambda*sigma_target*epsilon
            %
            % sigma_target is estimated from clean outer-training
            % data only.
            %
            % For each target, all noise levels and injection counts
            % reuse the same underlying Gaussian realization.
            %% ====================================================

            for target_idx = 1:num_targets

                f = targets(target_idx);

                sigma_target = std(Xtr(:,f),0,1);

                if ~isfinite(sigma_target)
                    sigma_target = 0;
                end

                %% Reproducible independent perturbations

                perturb_seed = base_seed+ ...
                    ds*1000000+ ...
                    (run-1)*1000+ ...
                    fold*100+f;

                rng(perturb_seed,'twister');

                Etr = randn(numel(tr),max_injections);
                Ete = randn(numel(te),max_injections);

                for noise_idx = 1:num_noise

                    lambda = noise_levels(noise_idx);

                    %% Generate maximum number of redundant copies

                    RedTrain = repmat( ...
                        Xtr(:,f),1,max_injections)+ ...
                        lambda*sigma_target*Etr;

                    RedTest = repmat( ...
                        Xte(:,f),1,max_injections)+ ...
                        lambda*sigma_target*Ete;

                    %% Evaluate nonzero injection levels only

                    for level_idx = 2:num_levels

                        n = injection_levels(level_idx);

                        Xtr_red = [
                            Xtr,RedTrain(:,1:n)
                        ];

                        Xte_red = [
                            Xte,RedTest(:,1:n)
                        ];

                        %% All methods share identical data

                        [acc,brier,c_selected] = ...
                            evaluate_all_methods( ...
                            Xtr_red,ytr,Xte_red,yte, ...
                            K,PPT,mode,sim_mode, ...
                            opts,method_seed);

                        ACC(target_idx,noise_idx, ...
                            level_idx,run,fold,:) = ...
                            reshape(acc,1,1,1,1,1,num_methods);

                        BRIER(target_idx,noise_idx, ...
                            level_idx,run,fold,:) = ...
                            reshape(brier,1,1,1,1,1,num_methods);

                        SELECTED_C(target_idx,noise_idx, ...
                            level_idx,run,fold) = c_selected;

                    end

                end

            end

            Runtime(run,fold) = toc(fold_timer);

            fprintf(['[%s] Run %02d/%02d | Fold %d/%d | ' ...
                     'Min=F%d (%+.2f pp) | ' ...
                     'Max=F%d (%+.2f pp) | Time=%.2f s\n'], ...
                dataset_name,run,num_runs,fold,Kfold, ...
                targets(1),100*delta(targets(1)), ...
                targets(2),100*delta(targets(2)), ...
                Runtime(run,fold));

        end

        fprintf('    Run %02d completed.\n',run);

    end

    %% ============================================================
    % 9. Run-Level Statistics
    %
    % Average five outer folds before calculating mean and SD.
    %
    % Dimensions:
    % target x noise x injection x run x method
    %% ============================================================

    assert(all(isfinite(ACC(:))), ...
        'Incomplete accuracy results.');

    assert(all(isfinite(BRIER(:))), ...
        'Incomplete Brier results.');

    assert(all(FoldAssignment(:) >= 1 & ...
               FoldAssignment(:) <= Kfold));

    RUN_ACC = reshape(mean(ACC,5), ...
        num_targets,num_noise,num_levels, ...
        num_runs,num_methods);

    RUN_BRIER = reshape(mean(BRIER,5), ...
        num_targets,num_noise,num_levels, ...
        num_runs,num_methods);

    %% Mean and SD across 20 runs

    MU = reshape(100*mean(RUN_ACC,4), ...
        num_targets,num_noise,num_levels,num_methods);

    SD = reshape(100*std(RUN_ACC,0,4), ...
        num_targets,num_noise,num_levels,num_methods);

    MB = reshape(mean(RUN_BRIER,4), ...
        num_targets,num_noise,num_levels,num_methods);

    SB = reshape(std(RUN_BRIER,0,4), ...
        num_targets,num_noise,num_levels,num_methods);

    summary_mean(ds,:,:,:,:) = reshape(MU, ...
        1,num_targets,num_noise,num_levels,num_methods);

    summary_std(ds,:,:,:,:) = reshape(SD, ...
        1,num_targets,num_noise,num_levels,num_methods);

    summary_brier(ds,:,:,:,:) = reshape(MB, ...
        1,num_targets,num_noise,num_levels,num_methods);

    summary_brier_std(ds,:,:,:,:) = reshape(SB, ...
        1,num_targets,num_noise,num_levels,num_methods);

    %% Save raw records

    all_fold_accuracy{ds} = ACC;
    all_run_accuracy{ds} = RUN_ACC;

    all_fold_brier{ds} = BRIER;
    all_run_brier{ds} = RUN_BRIER;

    all_selected_targets{ds} = SelectedTargets;
    all_selection_delta{ds} = SelectionDelta;
    all_feature_deltas{ds} = FeatureDeltas;

    all_selected_c{ds} = SELECTED_C;
    all_fold_assignment{ds} = FoldAssignment;

    all_runtime{ds} = Runtime;

    %% ============================================================
    % 10. Export Target Selection Records
    %
    % Both validation and outer-test accuracy changes are recorded.
    %
    % The actual test change is never used for target selection.
    %% ============================================================

    [RunID,FoldID] = ndgrid(1:num_runs,1:Kfold);

    for t = 1:num_targets

        selected = reshape(SelectedTargets(:,:,t),[],1);

        val_delta = 100*reshape(SelectionDelta(:,:,t),[],1);

        clean_acc = reshape( ...
            ACC(t,1,1,:,:,ID_DS),[],1);

        injected_acc = reshape( ...
            ACC(t,1,end,:,:,ID_DS),[],1);

        test_delta = 100*(injected_acc-clean_acc);

        T = table( ...
            repmat(string(dataset_name),num_runs*Kfold,1), ...
            RunID(:),FoldID(:), ...
            repmat(string(target_names{t}),num_runs*Kfold,1), ...
            selected,val_delta,test_delta, ...
            val_delta < -1e-12, ...
            val_delta > 1e-12, ...
            test_delta < -1e-12, ...
            test_delta > 1e-12, ...
            'VariableNames',{
            'Dataset'
            'Run'
            'Fold'
            'Target'
            'Selected_Feature'
            'Validation_Delta_pp'
            'Test_Delta_pp'
            'Validation_Negative'
            'Validation_Positive'
            'Test_Negative'
            'Test_Positive'
            });

        TargetSelectionTable = [TargetSelectionTable;T];

    end

    %% ============================================================
    % 11. Construct Accuracy and Robustness Tables
    %% ============================================================

    for t = 1:num_targets

        for q = 1:num_noise

            lambda = noise_levels(q);

            for m = 1:num_methods

                mu = reshape(MU(t,q,:,m),[],1);
                sd = reshape(SD(t,q,:,m),[],1);

                mb = reshape(MB(t,q,:,m),[],1);
                sb = reshape(SB(t,q,:,m),[],1);

                %% Original paper-ready table format

                result_strings = strings(1,num_levels);

                for j = 1:num_levels

                    result_strings(j) = sprintf( ...
                        '%.2f +/- %.2f',mu(j),sd(j));

                end

                delta_acc = mu(end)-mu(1);

                T = table( ...
                    string(dataset_name), ...
                    string(target_names{t}), ...
                    lambda, ...
                    string(method_names{m}), ...
                    result_strings(1), ...
                    result_strings(2), ...
                    result_strings(3), ...
                    result_strings(4), ...
                    result_strings(5), ...
                    result_strings(6), ...
                    delta_acc, ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Method'
                    'Copies_0'
                    'Copies_2'
                    'Copies_4'
                    'Copies_6'
                    'Copies_8'
                    'Copies_10'
                    'Delta_ACC_10_minus_0_pp'
                    });

                SummaryTable = [SummaryTable;T];

                %% Numeric summary

                T = table( ...
                    repmat(string(dataset_name),num_levels,1), ...
                    repmat(string(target_names{t}),num_levels,1), ...
                    repmat(lambda,num_levels,1), ...
                    repmat(string(method_names{m}),num_levels,1), ...
                    injection_levels(:), ...
                    mu,sd,mb,sb, ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Method'
                    'Copies'
                    'Mean_Accuracy'
                    'Accuracy_SD'
                    'Mean_Brier'
                    'Brier_SD'
                    });

                NumericTable = [NumericTable;T];

                %% Run-level performance

                R = 100*reshape(RUN_ACC(t,q,:,:,m), ...
                    num_levels,num_runs);

                B = reshape(RUN_BRIER(t,q,:,:,m), ...
                    num_levels,num_runs);

                %% MAAD:
                % Average absolute accuracy deviation from clean
                % performance, calculated separately in each run.

                run_MAAD = mean( ...
                    abs(R(2:end,:)-R(1,:)),1);

                run_delta = R(end,:)-R(1,:);

                run_brier_delta = B(end,:)-B(1,:);

                %% Robustness summary

                T = table( ...
                    string(dataset_name), ...
                    string(target_names{t}), ...
                    lambda, ...
                    string(method_names{m}), ...
                    mu(1),mu(end), ...
                    mean(run_delta),std(run_delta), ...
                    mean(run_MAAD),std(run_MAAD), ...
                    mean(mu), ...
                    mb(1),mb(end), ...
                    mean(run_brier_delta), ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Method'
                    'Clean_Accuracy'
                    'Accuracy_10_Copies'
                    'Mean_Delta_ACC_pp'
                    'Delta_ACC_SD'
                    'MAAD_pp'
                    'MAAD_SD'
                    'Mean_Curve_Accuracy'
                    'Clean_Brier'
                    'Brier_10_Copies'
                    'Brier_Change'
                    });

                RobustnessTable = [RobustnessTable;T];

                %% Complete run-level numerical records

                [LevelGrid,RunGrid] = ndgrid( ...
                    injection_levels,1:num_runs);

                nr = numel(LevelGrid);

                T = table( ...
                    repmat(string(dataset_name),nr,1), ...
                    repmat(string(target_names{t}),nr,1), ...
                    repmat(lambda,nr,1), ...
                    repmat(string(method_names{m}),nr,1), ...
                    RunGrid(:),LevelGrid(:), ...
                    R(:),B(:), ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Method'
                    'Run'
                    'Copies'
                    'Accuracy'
                    'Brier'
                    });

                RunLevelTable = [RunLevelTable;T];

            end

            %% Selected cluster numbers and compression ratios

            for j = 1:num_levels

                c_values = reshape( ...
                    SELECTED_C(t,q,j,:,:),[],1);

                total_features = d+injection_levels(j);

                T = table( ...
                    string(dataset_name), ...
                    string(target_names{t}), ...
                    lambda,injection_levels(j), ...
                    total_features, ...
                    mean(c_values),std(c_values), ...
                    100*(1-mean(c_values)/total_features), ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Copies'
                    'Total_Features'
                    'Mean_Selected_c'
                    'Selected_c_SD'
                    'Compression_Percent'
                    });

                ClusterTable = [ClusterTable;T];

            end

        end

    end

    %% ============================================================
    % 12. Statistical Tests
    %
    % Compare AH-CWEC with five baselines at 10 copies.
    %
    % Metrics:
    %   1. Accuracy at maximum injection
    %   2. MAAD over all nonzero injection levels
    %   3. Brier score at maximum injection
    %
    % Holm correction is applied across five baselines within
    % each dataset-target-noise-metric combination.
    %
    % Repeated CV runs are paired observations of the same dataset,
    % not independent real-world datasets.
    %% ============================================================

    baseline_ids = [1,3,4,5,6];

    for t = 1:num_targets

        for q = 1:num_noise

            %% Accuracy: higher is better

            A = 100*reshape( ...
                RUN_ACC(t,q,end,:,:), ...
                num_runs,num_methods);

            %% Brier: lower is better

            B = reshape( ...
                RUN_BRIER(t,q,end,:,:), ...
                num_runs,num_methods);

            %% MAAD: lower is better

            D = zeros(num_runs,num_methods);

            for m = 1:num_methods

                R = 100*reshape( ...
                    RUN_ACC(t,q,:,:,m), ...
                    num_levels,num_runs);

                D(:,m) = mean( ...
                    abs(R(2:end,:)-R(1,:)),1).';

            end

            metric_data = {A,D,B};

            metric_names = {
                'Accuracy_10_Copies'
                'MAAD'
                'Brier_10_Copies'
            };

            higher_better = [true,false,false];

            for metric_idx = 1:3

                V = metric_data{metric_idx};

                ours = V(:,ID_AHCWEC);

                raw_p = zeros(5,1);
                improvement = zeros(5,1);

                wins = zeros(5,1);
                ties = zeros(5,1);
                losses = zeros(5,1);

                for b = 1:5

                    baseline = V(:,baseline_ids(b));

                    if higher_better(metric_idx)

                        diff_values = ours-baseline;

                    else

                        diff_values = baseline-ours;

                    end

                    diff_values(abs(diff_values)<=1e-12) = 0;

                    improvement(b) = mean(diff_values);

                    wins(b) = sum(diff_values > 0);
                    ties(b) = sum(diff_values == 0);
                    losses(b) = sum(diff_values < 0);

                    if all(diff_values == 0)

                        raw_p(b) = 1;

                    else

                        raw_p(b) = signrank( ...
                            diff_values,0, ...
                            'method','exact', ...
                            'tail','both');

                    end

                end

                holm_p = holm_adjust(raw_p);

                T = table( ...
                    repmat(string(dataset_name),5,1), ...
                    repmat(string(target_names{t}),5,1), ...
                    repmat(noise_levels(q),5,1), ...
                    repmat(string(metric_names{metric_idx}),5,1), ...
                    repmat("AH-CWEC",5,1), ...
                    reshape(string(method_names(baseline_ids)),[],1), ...
                    improvement,wins,ties,losses, ...
                    raw_p,holm_p,holm_p<0.05, ...
                    'VariableNames',{
                    'Dataset'
                    'Target'
                    'Lambda'
                    'Metric'
                    'Method_A'
                    'Method_B'
                    'Improvement_A_over_B'
                    'Wins'
                    'Ties'
                    'Losses'
                    'Wilcoxon_p'
                    'Holm_p'
                    'Significant'
                    });

                StatisticsTable = [StatisticsTable;T];

            end

        end

    end

    %% Dataset-level console summary

    min_delta = 100*reshape(SelectionDelta(:,:,1),[],1);
    max_delta = 100*reshape(SelectionDelta(:,:,2),[],1);

    fprintf('\n====================================================\n');
    fprintf('%s: Dataset Summary\n',dataset_name);
    fprintf('====================================================\n');

    fprintf('Min-Delta mean validation change: %+.4f pp\n', ...
        mean(min_delta));

    fprintf('Max-Delta mean validation change: %+.4f pp\n', ...
        mean(max_delta));

    fprintf('Strict negative selection rate  : %.2f%%\n', ...
        100*mean(min_delta < -1e-12));

    fprintf('Strict positive selection rate  : %.2f%%\n', ...
        100*mean(max_delta > 1e-12));

    fprintf('Total dataset runtime           : %.2f s\n', ...
        sum(Runtime(:)));

end

%% ================================================================
% 13. Overall Robustness Summary
%% ================================================================

OverallSummary = table();

for t = 1:num_targets

    for q = 1:num_noise

        for m = 1:num_methods

            idx = ...
                RobustnessTable.Target == string(target_names{t}) & ...
                RobustnessTable.Lambda == noise_levels(q) & ...
                RobustnessTable.Method == string(method_names{m});

            T0 = RobustnessTable(idx,:);

            T = table( ...
                string(target_names{t}), ...
                noise_levels(q), ...
                string(method_names{m}), ...
                mean(T0.Clean_Accuracy), ...
                mean(T0.Accuracy_10_Copies), ...
                mean(T0.Mean_Delta_ACC_pp), ...
                mean(T0.MAAD_pp), ...
                mean(T0.Mean_Curve_Accuracy), ...
                mean(T0.Clean_Brier), ...
                mean(T0.Brier_10_Copies), ...
                'VariableNames',{
                'Target'
                'Lambda'
                'Method'
                'Mean_Clean_Accuracy'
                'Mean_Accuracy_10_Copies'
                'Mean_Delta_ACC_pp'
                'Mean_MAAD_pp'
                'Mean_Curve_Accuracy'
                'Mean_Clean_Brier'
                'Mean_Brier_10_Copies'
                });

            OverallSummary = [OverallSummary;T];

        end

    end

end

%% ================================================================
% 14. Target Selection Summary
%
% Report whether the minimum/maximum validation changes actually
% have the desired negative/positive signs.
%
% Also report whether these directions transfer to the independent
% outer-test set.
%% ================================================================

TargetSummary = table();

for ds = 1:num_datasets

    for t = 1:num_targets

        idx = ...
            TargetSelectionTable.Dataset == dataset_names(ds) & ...
            TargetSelectionTable.Target == string(target_names{t});

        T0 = TargetSelectionTable(idx,:);

        val_delta = T0.Validation_Delta_pp;
        test_delta = T0.Test_Delta_pp;

        val_sign = sign(val_delta);
        test_sign = sign(test_delta);

        val_sign(abs(val_delta)<=1e-12) = 0;
        test_sign(abs(test_delta)<=1e-12) = 0;

        if t == 1

            desired_val = mean(val_sign < 0)*100;
            desired_test = mean(test_sign < 0)*100;

        else

            desired_val = mean(val_sign > 0)*100;
            desired_test = mean(test_sign > 0)*100;

        end

        T = table( ...
            dataset_names(ds), ...
            string(target_names{t}), ...
            mean(val_delta),std(val_delta), ...
            mean(test_delta),std(test_delta), ...
            desired_val,desired_test, ...
            100*mean(val_sign == test_sign), ...
            'VariableNames',{
            'Dataset'
            'Target'
            'Mean_Validation_Delta_pp'
            'Validation_Delta_SD'
            'Mean_Test_Delta_pp'
            'Test_Delta_SD'
            'Desired_Validation_Sign_Percent'
            'Desired_Test_Sign_Percent'
            'Sign_Agreement_Percent'
            });

        TargetSummary = [TargetSummary;T];

    end

end

%% ================================================================
% 15. Feature Selection Frequency
%% ================================================================

FeatureFrequencyTable = table();

for ds = 1:num_datasets

    d = dataset_info(ds,2);

    targets = all_selected_targets{ds};

    for t = 1:num_targets

        selected = reshape(targets(:,:,t),[],1);

        counts = accumarray(selected,1,[d,1]);

        T = table( ...
            repmat(dataset_names(ds),d,1), ...
            repmat(string(target_names{t}),d,1), ...
            (1:d).', ...
            counts, ...
            100*counts/numel(selected), ...
            'VariableNames',{
            'Dataset'
            'Target'
            'Feature'
            'Selected_Count'
            'Selection_Percent'
            });

        FeatureFrequencyTable = [FeatureFrequencyTable;T];

    end

end

%% ================================================================
% 16. Experimental Configuration
%% ================================================================

DatasetConfigTable = table( ...
    dataset_names, ...
    string(dataset_list), ...
    dataset_info(:,1), ...
    dataset_info(:,2), ...
    dataset_info(:,3), ...
    'VariableNames',{
    'Dataset'
    'File'
    'Samples'
    'Features'
    'Classes'
    });

ReproducibilityTable = table( ...
    [
    "Number of datasets"
    "Number of methods"
    "Number of runs"
    "Outer CV"
    "Inner CV"
    "Reliability CV"
    "Target selection CV"
    "Base seed"
    "First run seed"
    "Last run seed"
    "Targets per outer fold"
    "Target selection baseline"
    "Target selection copies"
    "Target selection noise"
    "Target selection criterion"
    "Target selection data"
    "Target tie-breaking"
    "Injection levels"
    "Noise levels"
    "Noise model"
    "Noise scale"
    "Noise sharing"
    "Clean-data baseline"
    "Reliability"
    "Discriminability"
    "Topology"
    "Linkage"
    "Coarse anchors"
    "Fine radius"
    "Maximum inner evaluation samples"
    "Robustness metric"
    "Statistical test"
    "Holm correction scope"
    "Excluded datasets"
    ], ...
    [
    string(num_datasets)
    string(num_methods)
    string(num_runs)
    string(Kfold)+"-fold"
    string(base_opts.inner_folds)+"-fold"
    string(base_opts.reliability_folds)+"-fold"
    string(selection_folds)+"-fold"
    string(base_seed)
    string(run_seeds(1))
    string(run_seeds(end))
    "2 distinct features"
    "Classical D-S"
    string(selection_copies)
    "0: exact copies"
    "Minimum and maximum validation accuracy changes"
    "Outer training data only"
    "Deterministic distinct endpoints of sorted changes"
    strjoin(string(injection_levels),', ')
    strjoin(string(noise_levels),', ')
    "x_red = x + lambda*sigma*epsilon"
    "Clean outer-training standard deviation"
    "Shared Gaussian realizations across noise and copy levels"
    "Computed once per outer fold and reused"
    "OOF Balanced Accuracy"
    "Mutual Information"
    "Absolute Kendall"
    "Average"
    string(base_opts.num_coarse_steps)
    string(base_opts.fine_radius)
    string(base_opts.max_eval_samples)
    "Run-level mean absolute accuracy deviation"
    "Paired Wilcoxon signed-rank"
    "Five baselines per dataset-target-noise-metric"
    "Sonar and Soybean excluded, preserving executable dataset list"
    ], ...
    'VariableNames',{'Setting','Value'});

%% ================================================================
% 17. Export Excel Results
%
% Overwrite the existing original workbook.
%% ================================================================

if isfile(excel_file)
    delete(excel_file);
end

result_tables = {
    SummaryTable,           'Summary';
    NumericTable,           'Summary Numeric';
    OverallSummary,         'Overall Summary';
    RobustnessTable,        'Robustness Metrics';
    TargetSummary,          'Target Summary';
    TargetSelectionTable,   'Target Selection';
    FeatureFrequencyTable,  'Feature Frequency';
    StatisticsTable,        'Statistics';
    ClusterTable,           'Selected Clusters';
    RunLevelTable,          'Run Level';
    DatasetConfigTable,     'Dataset Config';
    ReproducibilityTable,   'Reproducibility'
};

for i = 1:size(result_tables,1)

    writetable( ...
        result_tables{i,1},excel_file, ...
        'Sheet',result_tables{i,2});

end

%% ================================================================
% 18. Save Raw MATLAB Results
%
% Overwrite the existing original MAT file.
%% ================================================================

save(mat_file, ...
    'dataset_list','dataset_names','dataset_info', ...
    'method_names','target_names', ...
    'num_runs','Kfold','base_seed','run_seeds', ...
    'base_opts','selection_copies','selection_folds', ...
    'inner_seed_offset','reliability_seed_offset', ...
    'injection_levels','noise_levels', ...
    'all_fold_accuracy','all_run_accuracy', ...
    'all_fold_brier','all_run_brier', ...
    'all_selected_targets','all_selection_delta', ...
    'all_feature_deltas','all_selected_c', ...
    'all_fold_assignment','all_runtime', ...
    'summary_mean','summary_std', ...
    'summary_brier','summary_brier_std', ...
    'SummaryTable','NumericTable','OverallSummary', ...
    'RobustnessTable','TargetSummary', ...
    'TargetSelectionTable','FeatureFrequencyTable', ...
    'StatisticsTable','ClusterTable','RunLevelTable', ...
    'DatasetConfigTable','ReproducibilityTable', ...
    '-v7.3');

%% ================================================================
% 19. Iris Robustness Figure
%
% 2 x 3 layout:
%
% Row 1: Min-Delta target
% Row 2: Max-Delta target
%
% Columns:
%   lambda = 0, 0.1, 0.2
%
% Times New Roman
% No internal titles
% Original filenames preserved
%% ================================================================

iris_idx = find(strcmpi(dataset_names,'iris'),1);

if ~isempty(iris_idx)

    fig = figure( ...
        'Color','w', ...
        'Position',[80,80,1600,850]);

    tl = tiledlayout(fig,2,3, ...
        'TileSpacing','compact', ...
        'Padding','compact');

    colors = lines(num_methods);

    markers = {'o','*','^','s','d','p'};

    h = gobjects(num_methods,1);

    %% Shared y-axis limits for all six panels

    iris_mu = summary_mean(iris_idx,:,:,:,:);
    iris_sd = summary_std(iris_idx,:,:,:,:);

    ymin = max(0,5*floor( ...
        (min(iris_mu(:)-iris_sd(:))-2)/5));

    ymax = min(105,5*ceil( ...
        (max(iris_mu(:)+iris_sd(:))+2)/5));

    if ymax <= ymin
        ymax = ymin+5;
    end

    for t = 1:num_targets

        for q = 1:num_noise

            panel_idx = (t-1)*num_noise+q;

            ax = nexttile(tl,panel_idx);

            hold(ax,'on');

            for m = 1:num_methods

                mu = reshape( ...
                    summary_mean(iris_idx,t,q,:,m),1,[]);

                sd = reshape( ...
                    summary_std(iris_idx,t,q,:,m),1,[]);

                line_width = 1.4;
                marker_size = 6;

                if m == ID_AHCWEC

                    line_width = 2.3;
                    marker_size = 8;

                end

                h(m) = errorbar( ...
                    ax,injection_levels,mu,sd, ...
                    'Color',colors(m,:), ...
                    'Marker',markers{m}, ...
                    'LineStyle','-', ...
                    'LineWidth',line_width, ...
                    'MarkerSize',marker_size, ...
                    'CapSize',3);

            end

            %% Axis formatting

            xticks(ax,injection_levels);

            xlim(ax,[-0.3,max_injections+0.3]);

            ylim(ax,[ymin,ymax]);

            grid(ax,'on');
            box(ax,'on');

            set(ax, ...
                'FontName','Times New Roman', ...
                'FontSize',12, ...
                'LineWidth',0.8, ...
                'TickDir','in', ...
                'GridAlpha',0.15);

            %% Panel identifiers below each subplot

            xlabel(ax,sprintf( ...
                '(%c) %s, \\lambda = %.1f', ...
                char(96+panel_idx), ...
                target_names{t},noise_levels(q)), ...
                'FontName','Times New Roman', ...
                'FontSize',12);

            hold(ax,'off');

        end

    end

    xlabel(tl,'Number of Redundant Copies', ...
        'FontName','Times New Roman', ...
        'FontSize',14);

    ylabel(tl,'Classification Accuracy (%)', ...
        'FontName','Times New Roman', ...
        'FontSize',14);

    lgd = legend(ax,h,method_names, ...
        'Orientation','horizontal', ...
        'FontName','Times New Roman', ...
        'FontSize',11, ...
        'NumColumns',3, ...
        'Box','off');

    lgd.Layout.Tile = 'north';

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
        'Resolution',600);

end

%% ================================================================
% 20. Final Console Summary
%% ================================================================

fprintf('\n====================================================\n');
fprintf('REDUNDANCY ROBUSTNESS EXPERIMENT COMPLETED\n');
fprintf('====================================================\n');

disp(TargetSummary);

disp(OverallSummary);

%% Count actual AH-CWEC outer model evaluations

num_evaluations = num_datasets*num_runs*Kfold* ...
    (1+num_targets*num_noise*(num_levels-1));

fprintf('\nAH-CWEC outer evaluations: %d\n',num_evaluations);

fprintf('Total runtime: %.2f minutes\n', ...
    toc(experiment_timer)/60);

fprintf('\nOutput files:\n');
fprintf('%s\n',excel_file);
fprintf('%s\n',mat_file);
fprintf('%s\n',figure_pdf);
fprintf('%s\n',figure_jpg);

fprintf('====================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Select Minimum-Delta and Maximum-Delta Features
%
% Only Classical D-S is used for screening.
%
% Efficiency:
%   Original feature BPAs are computed once per inner fold.
%   The already fused original BPA is reused.
%   Exact-copy evidence is appended sequentially.
%
% No AH-CWEC model is fitted during feature screening.

function [targets,delta,info] = select_target_features( ...
    X,y,K,PPT,num_copies,L,seed)

    [N,d] = size(X);

    y = y(:);

    L = min(L,min(accumarray(y,1,[K,1])));

    assert(L >= 2, ...
        'Insufficient samples for target selection CV.');

    old_rng = rng;
    cleanup = onCleanup(@() rng(old_rng));

    rng(seed,'twister');

    cv = cvpartition(y,'KFold',L);

    baseline_acc = zeros(L,1);
    injected_acc = zeros(L,d);

    info.folds = L;
    info.train_indices = cell(L,1);
    info.val_indices = cell(L,1);

    frequency = zeros(N,1);

    for l = 1:L

        tr = find(training(cv,l));
        va = find(test(cv,l));

        assert(isempty(intersect(tr,va)));
        assert(numel(union(tr,va)) == N);

        %% Independent Gaussian fitting

        [means,stds] = estimate_gaussian( ...
            X(tr,:),y(tr),K);

        %% Original validation BPAs

        BPA_set = generate_bpas( ...
            X(va,:),means,stds,K);

        Nv = numel(va);

        pred_clean = zeros(Nv,1);

        pred_injected = zeros(Nv,d);

        %% Evaluate every possible target feature

        for i = 1:Nv

            CBPA = BPA_set{i};

            % Do not renormalize intermediate fused mass here.
            % This preserves the original sequential fusion order.

            m_original = fuse_raw(CBPA,K);

            p = normalize_bba(m_original)*PPT;

            [~,pred_clean(i)] = max(p);

            for f = 1:d

                m = m_original;

                %% Append exact copies of feature f

                for copy_idx = 1:num_copies

                    m = DS_matrix_combination( ...
                        K,m,CBPA(f,:));

                end

                p = normalize_bba(m)*PPT;

                [~,pred_injected(i,f)] = max(p);

            end

        end

        baseline_acc(l) = mean(pred_clean == y(va));

        injected_acc(l,:) = ...
            mean(pred_injected == y(va),1);

        info.train_indices{l} = tr;
        info.val_indices{l} = va;

        frequency(va) = frequency(va)+1;

    end

    assert(all(frequency == 1), ...
        'Incomplete target-selection CV.');

    %% Mean inner-fold accuracy change

    delta = mean(injected_acc-baseline_acc,1);

    assert(all(isfinite(delta)));

    %% Deterministic selection of two distinct features
    %
    % Sort by accuracy change, then by feature index.
    %
    % If all changes are identical, the first and last features
    % are selected, rather than duplicating the same feature.

    order_table = [delta(:),(1:d).'];

    order_table = sortrows(order_table,[1,2]);

    targets = [
        order_table(1,2), ...
        order_table(end,2)
    ];

    info.baseline_accuracy = mean(baseline_acc);

    info.injected_accuracy = mean(injected_acc,1);

    info.delta = delta;

end


%% ================================================================
% 2. Evaluate Six Comparison Methods
%
% Shared Gaussian fitting and BPA generation.
%
% All methods receive the same training/test data.
%% ================================================================

function [accuracy,brier,c_selected] = evaluate_all_methods( ...
    Xtr,ytr,Xte,yte,K,PPT,mode,sim_mode,opts,method_seed)

    d = size(Xtr,2);

    N = size(Xte,1);

    num_methods = 6;

    nF = 2^K-1;

    %% Shared Gaussian fitting

    [means,stds] = estimate_gaussian(Xtr,ytr,K);

    %% Shared test BPAs

    BPA_set = generate_bpas(Xte,means,stds,K);

    %% Method 2: Final AH-CWEC

    model_ours = ClusterCompress_Nested_Weight( ...
        'train', ...
        Xtr,ytr,means,stds,K, ...
        mode,'auto',sim_mode,opts);

    assert(strcmp(model_ours.weight_mode,'W4'), ...
        'The final W4 model is required.');

    assert(strcmpi(model_ours.linkage_method,'average'), ...
        'Average linkage is required.');

    assert(strcmpi(model_ours.correlation_type,'Kendall'), ...
        'Kendall topology is required.');

    assert(max(abs( ...
        model_ours.alpha_f(:)- ...
        model_ours.oof_balanced_accuracy(:))) <= 1e-12, ...
        'Invalid reliability indicator.');

    c_selected = model_ours.selected_c;

    %% Methods 3 and 4: Global discounting

    dummy_BPA = zeros(d,nF);

    [~,alpha_K,~] = GlobalDiscount_Kendall( ...
        Xtr,dummy_BPA);

    alpha_K(~isfinite(alpha_K)) = 1;

    [~,alpha_MI,~] = GlobalDiscount_MI( ...
        Xtr,dummy_BPA);

    alpha_MI(~isfinite(alpha_MI)) = 1;

    %% Method 5: LBBFSA

    rng(method_seed,'twister');

    model_lbbfsa = LBBFSA('train',Xtr,ytr);

    %% Method 6: Yager-NIBF

    R = corr(Xtr, ...
        'Type','Kendall', ...
        'Rows','pairwise');

    R(~isfinite(R)) = 0;

    R = max(-1,min(1,R));

    R(1:d+1:end) = 1;

    lambda_matrix = 1-abs(R);

    %% Preallocate predictions

    pred = zeros(N,num_methods);

    prob = zeros(N,K,num_methods);

    %% Shared fallback choices for empty LBBFSA selections

    rng(method_seed+1,'twister');

    fallback_class = randi(K,N,1);

    %% Test all six methods

    for i = 1:N

        CBPA = BPA_set{i};

        %% 1. Classical D-S

        m = fuse_raw(CBPA,K);

        [pred(i,1),prob(i,:,1)] = ...
            classify_bpa(m,PPT);

        %% 2. AH-CWEC

        B = ClusterCompress_Nested_Weight( ...
            'compress',CBPA,model_ours);

        m = fuse_raw(B,K);

        [pred(i,2),prob(i,:,2)] = ...
            classify_bpa(m,PPT);

        %% 3. Global Discount (Kendall)

        m = GlobalDiscount_Kendall(alpha_K,CBPA);

        [pred(i,3),prob(i,:,3)] = ...
            classify_bpa(m,PPT);

        %% 4. Global Discount (MI)

        m = GlobalDiscount_MI(alpha_MI,CBPA);

        [pred(i,4),prob(i,:,4)] = ...
            classify_bpa(m,PPT);

        %% 5. LBBFSA

        B = LBBFSA('select',CBPA,model_lbbfsa);

        if isempty(B)

            % Preserve the original random classification fallback.
            % Uniform probabilities represent this fallback.

            pred(i,5) = fallback_class(i);

            prob(i,:,5) = ones(1,K)/K;

        else

            m = fuse_raw(B,K);

            [pred(i,5),prob(i,:,5)] = ...
                classify_bpa(m,PPT);

        end

        %% 6. Yager-NIBF

        [m,~,~,~] = ...
            Aggregation_NonIndependent_BeliefStructures( ...
            CBPA,lambda_matrix);

        [pred(i,6),prob(i,:,6)] = ...
            classify_bpa(m,PPT);

    end

    %% Classification accuracy

    accuracy = mean(pred == yte(:),1);

    %% Multiclass Brier Score

    Y = zeros(N,K);

    Y(sub2ind([N,K],(1:N).',yte(:))) = 1;

    brier = zeros(1,num_methods);

    for m = 1:num_methods

        P = prob(:,:,m);

        assert(all(isfinite(P(:))));

        assert(all(abs(sum(P,2)-1) <= 1e-8));

        brier(m) = mean(sum((P-Y).^2,2));

    end

end


%% 3. Dataset Loading

function [X,y,K] = load_dataset(filename)

    assert(isfile(filename), ...
        'Dataset not found: %s',filename);

    T = readtable(filename);

    [N,p] = size(T);

    X = zeros(N,p-1);

    for f = 1:p-1

        col = T{:,f};

        if isnumeric(col) || islogical(col)

            X(:,f) = double(col);

        else

            X(:,f) = str2double(string(col));

        end

    end

    assert(all(isfinite(X(:))), ...
        'Invalid numerical feature values.');

    y_cat = categorical(T{:,end});

    assert(~any(isundefined(y_cat)), ...
        'Missing class labels.');

    K = numel(categories(y_cat));

    y = double(y_cat);
    y = y(:);

end


%% 4. Gaussian Parameter Estimation

function [means,stds] = estimate_gaussian(X,y,K)

    d = size(X,2);

    means = zeros(K,d);
    stds = zeros(K,d);

    for k = 1:K

        Xk = X(y == k,:);

        assert(~isempty(Xk), ...
            'Missing class in training subset.');

        means(k,:) = mean(Xk,1);

        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% 5. Feature-Level BPA Generation
%
% Gaussian density calculation is vectorized across features.
% The original Gaussian_BPA function remains unchanged.

function BPA_set = generate_bpas(X,means,stds,K)

    [N,d] = size(X);

    nF = 2^K-1;

    BPA_set = cell(N,1);

    for i = 1:N

        %% Calculate all Gaussian densities simultaneously

        scores = normpdf( ...
            repmat(X(i,:),K,1),means,stds);

        s = sum(scores,1);

        valid = isfinite(s) & s > 1e-12;

        probs = ones(K,d)/K;

        probs(:,valid) = scores(:,valid)./s(valid);

        %% BPA generation

        CBPA = zeros(d,nF);

        for f = 1:d

            m = Gaussian_BPA(K,probs(:,f).');

            assert(numel(m) == nF, ...
                'Invalid BPA dimension.');

            CBPA(f,:) = normalize_bba(m);

        end

        BPA_set{i} = CBPA;

    end

end


%% 6. Sequential Dempster Combination
%
% Return the original fusion result without additional
% intermediate normalization.

function m = fuse_raw(B,K)

    assert(~isempty(B),'Empty BPA matrix.');

    m = B(1,:);

    for i = 2:size(B,1)

        m = DS_matrix_combination(K,m,B(i,:));

    end

end


%% 7. Pignistic Classification

function [pred,prob] = classify_bpa(m,PPT)

    m = normalize_bba(m);

    assert(numel(m) == size(PPT,1), ...
        'Invalid fused BPA dimension.');

    prob = m*PPT;

    [~,pred] = max(prob);

end


%% 8. BPA Normalization

function m = normalize_bba(m)

    m = max(m(:).',0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end


%% 9. Pignistic Probability Transformation Matrix
%
% Constructed once per dataset.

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


%% 10. Holm Multiple-Comparison Correction

function adjusted = holm_adjust(p)

    adjusted = nan(size(p));

    valid = find(isfinite(p));

    if isempty(valid)
        return;
    end

    [q,order] = sort(p(valid));

    M = numel(q);

    h = zeros(M,1);

    for i = 1:M

        h(i) = min(1,(M-i+1)*q(i));

        if i > 1

            h(i) = max(h(i),h(i-1));

        end

    end

    adjusted(valid(order)) = h;

end