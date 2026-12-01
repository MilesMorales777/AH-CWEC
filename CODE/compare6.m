%% ================================================================
% Experiment_Weight_Comparison.m
%
% Experiment B.2:
% Comparative Analysis of Reliability and Discriminability Estimation
%
% W0: Resubstitution Accuracy + Original Fisher
% W1: OOF Accuracy + Original Fisher
% W2: OOF Balanced Accuracy + Original Fisher
% W3: OOF Balanced Accuracy + Sample-weighted Fisher
% W4: OOF Balanced Accuracy + MI
%
% Outer CV       : 5-fold x 50 runs
% Inner CV       : 3-fold
% Reliability CV : 3-fold (W1-W4)
%
% All output files are saved in the parent directory.
%% ================================================================

clc;
clear;
close all;

%% 1. Experimental Configuration

num_runs = 50;
Kfold = 5;
base_seed = 2026;

mode = 'default';
sim_mode = 'exact';

weight_modes = {'W0'; 'W1'; 'W2'; 'W3'; 'W4'};

method_names = {
    'Resub-Acc + Fisher'
    'OOF-Acc + Fisher'
    'OOF-BA + Fisher'
    'OOF-BA + Weighted Fisher'
    'OOF-BA + MI'
};

num_methods = numel(weight_modes);

inner_opts = struct( ...
    'inner_folds', 3, ...
    'reliability_folds', 3, ...
    'max_eval_samples', 250, ...
    'num_coarse_steps', 12, ...
    'fine_radius', 2, ...
    'inner_seed', [], ...
    'reliability_seed', []);

inner_seed_offset = 10000;
reliability_seed_offset = 50000;

%% 2. Dataset Configuration

datasets = {
    'Iris',             'iris.xlsx',             3;
    'Seeds',            'seeds.xlsx',            3;
    'Wine',             'wine.xlsx',             3;
    'Balance',          'balance.xlsx',          3;
    'Diabetes',         'diabetes.xlsx',         2;
    'Haberman',         'haberman.xlsx',         2;
    'Liver-disorders',  'liver-disorders.xlsx',  2;
    'Planning',         'planning.xlsx',         2;
    'Sonar',            'sonar.xlsx',            2;
    'Soybean',          'soybean.xlsx',          4
};

% Quick debugging:
% datasets = datasets(10, :);
% num_runs = 1;

num_datasets = size(datasets, 1);

run_seeds = base_seed+(0:num_runs-1);

%% 3. Paths and Dependencies

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);
data_dir = code_dir;

addpath(code_dir);

output_file = fullfile(parent_dir, ...
    'Experiment_Weight_Comparison.xlsx');

mat_file = fullfile(parent_dir, ...
    'Experiment_Weight_Comparison.mat');

accuracy_pdf = fullfile(parent_dir, ...
    'Weight_Comparison_Accuracy.pdf');

brier_pdf = fullfile(parent_dir, ...
    'Weight_Comparison_Brier.pdf');

diagnosis_pdf = fullfile(parent_dir, ...
    'Weight_Comparison_Diagnosis.pdf');

required = {
    'ClusterCompress_Nested_Weight'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required)

    assert(exist(required{i}, 'file') ~= 0, ...
        'Missing dependency: %s.m', required{i});

end

fprintf('============================================================\n');
fprintf('Experiment B.2: Weighting Mechanism Comparison\n');
fprintf('============================================================\n');
fprintf('Datasets       : %d\n', num_datasets);
fprintf('Methods        : %d\n', num_methods);
fprintf('Outer CV       : %d-fold x %d runs\n', Kfold, num_runs);
fprintf('Inner CV       : %d-fold\n', inner_opts.inner_folds);
fprintf('Reliability CV : %d-fold\n', inner_opts.reliability_folds);
fprintf('Base seed      : %d\n', base_seed);
fprintf('Output path    : %s\n', parent_dir);
fprintf('============================================================\n');

%% 4. Result Containers
% Dimensions: dataset x method x run x outer fold

dims = [num_datasets, num_methods, num_runs, Kfold];

ACC = nan(dims);
BRIER = nan(dims);
TIME = nan(dims);

SELECTED_C = nan(dims);
COMPRESSION = nan(dims);

INNER_ACC = nan(dims);
SELECTION_TIME = nan(dims);
REFIT_TIME = nan(dims);
WEIGHT_TIME = nan(dims);

CANDIDATE_COUNT = nan(dims);

% Weight diagnostic quantities.
WEIGHT_ENTROPY = nan(dims);
EFFECTIVE_FEATURES = nan(dims);
TOP1_WEIGHT = nan(dims);
TOP3_WEIGHT = nan(dims);
TOP5_WEIGHT = nan(dims);

RESUB_ACC = nan(dims);
OOF_ACC = nan(dims);
OOF_BA = nan(dims);
RESUB_OOF_GAP = nan(dims);

OOF_FOLDS = nan(dims);

AUDIT_PASS = false(dims);

COMMON_TIME = nan(num_datasets, num_runs, Kfold);

dataset_info = zeros(num_datasets, 3);

all_predictions = cell(num_datasets, 1);
all_probabilities = cell(num_datasets, 1);
all_labels = cell(num_datasets, 1);
all_class_names = cell(num_datasets, 1);

all_feature_weights = cell(num_datasets, 1);
all_alpha = cell(num_datasets, 1);
all_Q_raw = cell(num_datasets, 1);
all_Q_normalized = cell(num_datasets, 1);

all_resub_accuracy = cell(num_datasets, 1);
all_oof_accuracy = cell(num_datasets, 1);
all_oof_balanced_accuracy = cell(num_datasets, 1);

all_validation = cell(dims);

all_outer_train = cell(num_datasets, num_runs, Kfold);
all_outer_test = cell(num_datasets, num_runs, Kfold);

all_fold_assignment = cell(num_datasets, 1);

%% ================================================================
% 5. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    dataset_name = datasets{ds, 1};
    data_file = fullfile(data_dir, datasets{ds, 2});
    K = datasets{ds, 3};

    %% 5.1 Load dataset

    [X, y, classes] = load_dataset(data_file, K);

    [N, d] = size(X);

    dataset_info(ds, :) = [N, d, K];

    all_labels{ds} = y;
    all_class_names{ds} = classes;

    counts = accumarray(y, 1, [K, 1]);

    assert(all(counts >= Kfold), ...
        'Insufficient samples for outer CV: %s.', dataset_name);

    fprintf('\n############################################################\n');
    fprintf('Dataset %d/%d: %s\n', ...
        ds, num_datasets, dataset_name);
    fprintf('Samples=%d | Features=%d | Classes=%d\n', N, d, K);
    fprintf('############################################################\n');

    %% 5.2 Dataset-specific result containers

    Predictions = zeros(N, num_runs, num_methods);

    Probabilities = zeros(N, K, num_runs, num_methods);

    FoldAssignment = zeros(N, num_runs);

    FeatureWeights = nan(num_runs, Kfold, num_methods, d);

    Alpha = nan(num_runs, Kfold, num_methods, d);

    QRaw = nan(num_runs, Kfold, num_methods, d);

    QNormalized = nan(num_runs, Kfold, num_methods, d);

    ResubAccuracy = nan(num_runs, Kfold, num_methods, d);

    OOFAccuracy = nan(num_runs, Kfold, num_methods, d);

    OOFBalancedAccuracy = nan(num_runs, Kfold, num_methods, d);

    PPT = build_ppt(K);

    %% ============================================================
    % 6. Repeated Outer Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        rng(run_seeds(run), 'twister');

        cv = cvpartition(y, 'KFold', Kfold);

        for fold = 1:Kfold

            %% 6.1 Shared outer training/test split

            tr = training(cv, fold);
            te = test(cv, fold);

            assert(~any(tr & te), ...
                'Outer training/test overlap.');

            assert(all(tr | te), ...
                'Incomplete outer partition.');

            X_train = X(tr, :);
            y_train = y(tr);

            X_test = X(te, :);
            y_test = y(te);

            n_test = numel(y_test);

            outer_train = find(tr);
            outer_test = find(te);

            all_outer_train{ds, run, fold} = outer_train;
            all_outer_test{ds, run, fold} = outer_test;

            FoldAssignment(te, run) = fold;

            %% 6.2 Shared deterministic seeds

            fold_opts = inner_opts;

            fold_opts.inner_seed = ...
                base_seed + inner_seed_offset + ...
                (run-1)*Kfold + fold;

            fold_opts.reliability_seed = ...
                fold_opts.inner_seed + ...
                reliability_seed_offset;

            % The five configurations share identical random seeds.
            % In particular, W1-W4 use identical OOF partitions.

            %% 6.3 Shared Gaussian fitting and test BPAs

            t_common = tic;

            [means, stds] = estimate_gaussian( ...
                X_train, y_train, K);

            CBPA_test = generate_bpas( ...
                X_test, means, stds, K);

            common_time = toc(t_common);

            COMMON_TIME(ds, run, fold) = common_time;

            Y_true = zeros(n_test, K);

            Y_true(sub2ind([n_test, K], ...
                (1:n_test).', y_test)) = 1;

            %% Reference records for shared-partition checks

            reference_validation = [];
            reference_oof = [];

            %% ====================================================
            % 7. Evaluate W0-W4
            %% ====================================================

            for m = 1:num_methods

                fold_opts.weight_mode = weight_modes{m};

                try

                    %% 7.1 Train nested model

                    t_train = tic;

                    model = ClusterCompress_Nested_Weight( ...
                        'train', ...
                        X_train, y_train, ...
                        means, stds, K, ...
                        mode, 'auto', sim_mode, ...
                        fold_opts);

                    train_time = toc(t_train);

                    %% 7.2 Validate model and data isolation

                    assert(model.c == model.selected_c, ...
                        'Selected and actual cluster counts differ.');

                    assert(strcmp(model.weight_mode, ...
                        weight_modes{m}), ...
                        'Incorrect weighting configuration.');

                    assert(isequaln(model.means, means), ...
                        'Final Gaussian means differ.');

                    assert(isequaln(model.stds, stds), ...
                        'Final Gaussian stds differ.');

                    v = audit_validation( ...
                        model, y_train, ...
                        outer_train, outer_test, fold_opts);

                    % Verify identical Level-2 partitions for W0-W4.

                    if m == 1

                        reference_validation = v;

                    else

                        assert(isequal( ...
                            reference_validation.inner_train_indices, ...
                            v.inner_train_indices), ...
                            'Methods use different inner training folds.');

                        assert(isequal( ...
                            reference_validation.inner_val_indices, ...
                            v.inner_val_indices), ...
                            'Methods use different inner validation folds.');

                        assert(isequal( ...
                            reference_validation.eval_indices, ...
                            v.eval_indices), ...
                            'Methods use different evaluation samples.');

                    end

                    % Verify identical Level-3 partitions and
                    % OOF reliability results for W1-W4.

                    if m == 2

                        reference_oof = struct( ...
                            'final', model.weight_diagnostics, ...
                            'inner', {v.inner_weight_diagnostics});

                    elseif m > 2

                        check_shared_oof( ...
                            reference_oof.final, ...
                            model.weight_diagnostics);

                        for l = 1:numel(v.inner_weight_diagnostics)

                            check_shared_oof( ...
                                reference_oof.inner{l}, ...
                                v.inner_weight_diagnostics{l});

                        end

                    end

                    AUDIT_PASS(ds, m, run, fold) = true;

                    all_validation{ds, m, run, fold} = v;

                    %% 7.3 Independent outer-test evaluation

                    t_test = tic;

                    pred = zeros(n_test, 1);
                    prob = zeros(n_test, K);

                    for j = 1:n_test

                        B_cluster = ...
                            ClusterCompress_Nested_Weight( ...
                            'compress', CBPA_test{j}, model);

                        [pred(j), prob(j, :)] = ...
                            fuse_and_predict(B_cluster, K, PPT);

                    end

                    test_time = toc(t_test);

                    assert(all(pred >= 1 & pred <= K), ...
                        'Invalid predicted labels.');

                    assert(all(isfinite(prob(:))), ...
                        'Nonfinite predicted probabilities.');

                    %% 7.4 Classification performance

                    ACC(ds, m, run, fold) = ...
                        mean(pred == y_test);

                    BRIER(ds, m, run, fold) = ...
                        mean(sum((prob-Y_true).^2, 2));

                    TIME(ds, m, run, fold) = ...
                        common_time + train_time + test_time;

                    Predictions(te, run, m) = pred;

                    Probabilities(te, :, run, m) = prob;

                    %% 7.5 Adaptive-selection information

                    SELECTED_C(ds, m, run, fold) = ...
                        model.selected_c;

                    COMPRESSION(ds, m, run, fold) = ...
                        1-model.selected_c/d;

                    INNER_ACC(ds, m, run, fold) = ...
                        model.inner_val_accuracy;

                    SELECTION_TIME(ds, m, run, fold) = ...
                        model.selection_time;

                    REFIT_TIME(ds, m, run, fold) = ...
                        model.refit_time;

                    candidates = unique([
                        v.coarse_candidates(:);
                        v.fine_candidates(:)
                    ]);

                    CANDIDATE_COUNT(ds, m, run, fold) = ...
                        numel(candidates);

                    %% 7.6 Weight diagnostics

                    info = model.weight_diagnostics;

                    FeatureWeights(run, fold, m, :) = ...
                        reshape(info.normalized_weights, 1, 1, 1, d);

                    Alpha(run, fold, m, :) = ...
                        reshape(info.alpha_f, 1, 1, 1, d);

                    QRaw(run, fold, m, :) = ...
                        reshape(info.Q_raw, 1, 1, 1, d);

                    QNormalized(run, fold, m, :) = ...
                        reshape(info.Q_f, 1, 1, 1, d);

                    ResubAccuracy(run, fold, m, :) = ...
                        reshape(info.resub_accuracy, 1, 1, 1, d);

                    OOFAccuracy(run, fold, m, :) = ...
                        reshape(info.oof_accuracy, 1, 1, 1, d);

                    OOFBalancedAccuracy(run, fold, m, :) = ...
                        reshape(info.oof_balanced_accuracy, ...
                        1, 1, 1, d);

                    WEIGHT_ENTROPY(ds, m, run, fold) = ...
                        info.weight_entropy;

                    EFFECTIVE_FEATURES(ds, m, run, fold) = ...
                        info.effective_features;

                    TOP1_WEIGHT(ds, m, run, fold) = ...
                        info.top1_weight;

                    TOP3_WEIGHT(ds, m, run, fold) = ...
                        info.top3_weight;

                    TOP5_WEIGHT(ds, m, run, fold) = ...
                        info.top5_weight;

                    RESUB_ACC(ds, m, run, fold) = ...
                        mean(info.resub_accuracy);

                    OOF_ACC(ds, m, run, fold) = ...
                        mean(info.oof_accuracy, 'omitnan');

                    OOF_BA(ds, m, run, fold) = ...
                        mean(info.oof_balanced_accuracy, 'omitnan');

                    RESUB_OOF_GAP(ds, m, run, fold) = ...
                        mean(info.resub_oof_gap, 'omitnan');

                    OOF_FOLDS(ds, m, run, fold) = ...
                        info.actual_oof_folds;

                    %% Total weight-estimation time
                    % Includes all inner fits and the final refit.

                    weight_time = info.weight_time;

                    for l = 1:numel(v.inner_weight_diagnostics)

                        weight_time = weight_time + ...
                            v.inner_weight_diagnostics{l}.weight_time;

                    end

                    WEIGHT_TIME(ds, m, run, fold) = weight_time;

                catch ME

                    fprintf('\n[EXPERIMENT ERROR]\n');
                    fprintf('Dataset : %s\n', dataset_name);
                    fprintf('Method  : %s\n', weight_modes{m});
                    fprintf('Run     : %d\n', run);
                    fprintf('Fold    : %d\n', fold);
                    fprintf('Reason  : %s\n', ME.message);

                    rethrow(ME);

                end

            end

        end

        %% 7.7 Print run-level results

        fprintf('[%s] Run %02d/%02d | ', ...
            dataset_name, run, num_runs);

        for m = 1:num_methods

            acc_run = mean( ...
                reshape(ACC(ds, m, run, :), [], 1))*100;

            fprintf('%s=%.2f%%', weight_modes{m}, acc_run);

            if m < num_methods
                fprintf(' | ');
            end

        end

        fprintf('\n');

    end

    %% 8. Store dataset-level raw records

    assert(all(Predictions(:) >= 1 & ...
               Predictions(:) <= K), ...
        'Incomplete outer-test predictions.');

    assert(all(FoldAssignment(:) >= 1), ...
        'Incomplete outer-fold assignments.');

    all_predictions{ds} = Predictions;
    all_probabilities{ds} = Probabilities;

    all_feature_weights{ds} = FeatureWeights;
    all_alpha{ds} = Alpha;

    all_Q_raw{ds} = QRaw;
    all_Q_normalized{ds} = QNormalized;

    all_resub_accuracy{ds} = ResubAccuracy;
    all_oof_accuracy{ds} = OOFAccuracy;

    all_oof_balanced_accuracy{ds} = OOFBalancedAccuracy;

    all_fold_assignment{ds} = FoldAssignment;

    %% 8.1 Dataset-level console summary

    fprintf('\n============================================================\n');
    fprintf('%s: Weight Comparison Summary\n', dataset_name);
    fprintf('============================================================\n');

    for m = 1:num_methods

        fold_acc = reshape( ...
            ACC(ds, m, :, :), num_runs, Kfold);

        run_acc = mean(fold_acc, 2)*100;

        mean_c = mean( ...
            reshape(SELECTED_C(ds, m, :, :), [], 1));

        mean_time = mean( ...
            reshape(TIME(ds, m, :, :), [], 1))*1000;

        mean_brier = mean( ...
            reshape(BRIER(ds, m, :, :), [], 1));

        fprintf( ...
            ['%s | ACC=%.2f +/- %.2f%% | ' ...
             'Brier=%.5f | c*=%.2f | Time=%.2f ms\n'], ...
            weight_modes{m}, ...
            mean(run_acc), std(run_acc), ...
            mean_brier, mean_c, mean_time);

    end

end

%% ================================================================
% 9. Aggregate Classification Results
%% ================================================================

assert(all(AUDIT_PASS(:)), ...
    'One or more validation audits failed.');

assert(all(isfinite(ACC(:))), ...
    'Incomplete accuracy records.');

assert(all(isfinite(BRIER(:))), ...
    'Incomplete Brier score records.');

%% 9.1 Run-level accuracy and Brier score

Run_ACC = mean(ACC, 4)*100;

Run_Brier = mean(BRIER, 4);

Run_TIME = mean(TIME, 4);

Mean_ACC = mean(Run_ACC, 3);
Std_ACC = std(Run_ACC, 0, 3);

Mean_Brier = mean(Run_Brier, 3);
Std_Brier = std(Run_Brier, 0, 3);

Mean_TIME = mean(Run_TIME, 3);
Std_TIME = std(Run_TIME, 0, 3);

%% 9.2 Balanced Accuracy and Macro-F1
% Compute each metric from complete out-of-fold predictions
% within each run, then summarize across repeated runs.

Run_BA = nan(num_datasets, num_methods, num_runs);

Run_F1 = nan(num_datasets, num_methods, num_runs);

Confusion = cell(num_datasets, num_methods);

ClassMetrics = cell(num_datasets, num_methods);

for ds = 1:num_datasets

    y = all_labels{ds};

    K = datasets{ds, 3};

    classes = all_class_names{ds};

    P = all_predictions{ds};

    for m = 1:num_methods

        C_total = zeros(K, K);

        for run = 1:num_runs

            yp = P(:, run, m);

            C = confusionmat(y, yp, 'Order', 1:K);

            C_total = C_total+C;

            [BA, F1] = classification_metrics(C);

            Run_BA(ds, m, run) = BA*100;

            Run_F1(ds, m, run) = F1*100;

        end

        Confusion{ds, m} = C_total;

        TP = diag(C_total);

        precision = TP./max(sum(C_total, 1).', 1);

        recall = TP./max(sum(C_total, 2), 1);

        f1 = 2*precision.*recall./ ...
            max(precision+recall, eps);

        ClassMetrics{ds, m} = table( ...
            string(classes(:)), ...
            sum(C_total, 2), ...
            sum(C_total, 1).', ...
            precision*100, ...
            recall*100, ...
            f1*100, ...
            'VariableNames', {
            'Class'
            'TrueCount'
            'PredictedCount'
            'Precision'
            'Recall'
            'F1'
            });

    end

end

Mean_BA = mean(Run_BA, 3);
Std_BA = std(Run_BA, 0, 3);

Mean_F1 = mean(Run_F1, 3);
Std_F1 = std(Run_F1, 0, 3);

%% 9.3 Adaptive-selection statistics

Mean_C = aggregate_folds(SELECTED_C);

Std_C = aggregate_fold_std(SELECTED_C);

Mean_Compression = aggregate_folds(COMPRESSION)*100;

Mean_Inner_ACC = aggregate_folds(INNER_ACC)*100;

Mean_Selection_Time = aggregate_folds(SELECTION_TIME);

Mean_Refit_Time = aggregate_folds(REFIT_TIME);

Mean_Candidate_Count = aggregate_folds(CANDIDATE_COUNT);

%% 9.4 Weighting diagnostics

Mean_Weight_Time = aggregate_folds(WEIGHT_TIME);

Mean_Entropy = aggregate_folds(WEIGHT_ENTROPY);

Mean_Effective_Features = ...
    aggregate_folds(EFFECTIVE_FEATURES);

Mean_Top1 = aggregate_folds(TOP1_WEIGHT)*100;

Mean_Top3 = aggregate_folds(TOP3_WEIGHT)*100;

Mean_Top5 = aggregate_folds(TOP5_WEIGHT)*100;

Mean_Resub_ACC = aggregate_folds(RESUB_ACC)*100;

Mean_OOF_ACC = aggregate_folds(OOF_ACC)*100;

Mean_OOF_BA = aggregate_folds(OOF_BA)*100;

Mean_Resub_OOF_Gap = ...
    aggregate_folds(RESUB_OOF_GAP)*100;

%% ================================================================
% 10. Statistical Analysis
%
% Each dataset is treated as one statistical block.
% Repeated folds are not treated as independent datasets.
%% ================================================================

Ranks_ACC = zeros(num_datasets, num_methods);

Ranks_Brier = zeros(num_datasets, num_methods);

for ds = 1:num_datasets

    Ranks_ACC(ds, :) = tiedrank(-Mean_ACC(ds, :));

    Ranks_Brier(ds, :) = tiedrank(Mean_Brier(ds, :));

end

Average_Rank_ACC = mean(Ranks_ACC, 1);

Average_Rank_Brier = mean(Ranks_Brier, 1);

%% 10.1 Friedman and Iman-Davenport tests

if num_datasets >= 2

    [p_friedman_acc, Q_acc, F_acc, p_ID_acc] = ...
        friedman_analysis(Mean_ACC);

    [p_friedman_brier, Q_brier, F_brier, p_ID_brier] = ...
        friedman_analysis(Mean_Brier);

else

    p_friedman_acc = NaN;
    Q_acc = NaN;
    F_acc = NaN;
    p_ID_acc = NaN;

    p_friedman_brier = NaN;
    Q_brier = NaN;
    F_brier = NaN;
    p_ID_brier = NaN;

end

GlobalTests = table( ...
    ["Accuracy"; "Brier Score"], ...
    [Q_acc; Q_brier], ...
    [p_friedman_acc; p_friedman_brier], ...
    [F_acc; F_brier], ...
    [p_ID_acc; p_ID_brier], ...
    'VariableNames', {
    'Metric'
    'Friedman_ChiSquare'
    'Friedman_p'
    'Iman_Davenport_F'
    'Iman_Davenport_p'
    });

%% 10.2 Planned pairwise comparisons

% W0 vs W1: Independent reliability estimation
% W1 vs W2: Class-balanced reliability estimation
% W2 vs W3: Sample-weighted Fisher
% W2 vs W4: MI instead of Fisher

planned_pairs = [
    1, 2;
    2, 3;
    3, 4;
    3, 5
];

Pairwise_ACC = pairwise_analysis( ...
    Mean_ACC, planned_pairs, weight_modes, true);

Pairwise_Brier = pairwise_analysis( ...
    Mean_Brier, planned_pairs, weight_modes, false);

% Direct comparisons against the original W0 baseline.

baseline_pairs = [
    1, 2;
    1, 3;
    1, 4;
    1, 5
];

Baseline_ACC = pairwise_analysis( ...
    Mean_ACC, baseline_pairs, weight_modes, true);

Baseline_Brier = pairwise_analysis( ...
    Mean_Brier, baseline_pairs, weight_modes, false);

%% ================================================================
% 11. Construct Result Tables
%% ================================================================

dataset_names = string(datasets(:, 1));

method_columns = weight_modes.';

%% 11.1 Overall summary

OverallSummary = table( ...
    string(weight_modes), ...
    string(method_names), ...
    mean(Mean_ACC, 1).', ...
    mean(Std_ACC, 1).', ...
    mean(Mean_BA, 1).', ...
    mean(Mean_F1, 1).', ...
    mean(Mean_Brier, 1).', ...
    Average_Rank_ACC.', ...
    Average_Rank_Brier.', ...
    mean(Mean_C, 1).', ...
    mean(Mean_Compression, 1).', ...
    mean(Mean_TIME, 1).'*1000, ...
    mean(Mean_Weight_Time, 1).'*1000, ...
    'VariableNames', {
    'Configuration'
    'WeightingMechanism'
    'Mean_Accuracy'
    'Mean_Accuracy_SD'
    'Mean_Balanced_Accuracy'
    'Mean_Macro_F1'
    'Mean_Brier'
    'Accuracy_Rank'
    'Brier_Rank'
    'Mean_Selected_c'
    'Mean_Compression_Percent'
    'Runtime_ms'
    'Weight_Estimation_ms'
    });

%% 11.2 Paper-ready accuracy table

AccuracyText = strings(num_datasets, num_methods);

for ds = 1:num_datasets

    for m = 1:num_methods

        AccuracyText(ds, m) = sprintf( ...
            '%.2f +/- %.2f', ...
            Mean_ACC(ds, m), Std_ACC(ds, m));

    end

end

AccuracyTable = make_dataset_table( ...
    AccuracyText, dataset_names, method_columns);

MeanAccuracyTable = make_dataset_table( ...
    Mean_ACC, dataset_names, method_columns);

StdAccuracyTable = make_dataset_table( ...
    Std_ACC, dataset_names, method_columns);

BalancedAccuracyTable = make_dataset_table( ...
    Mean_BA, dataset_names, method_columns);

BalancedAccuracyStdTable = make_dataset_table( ...
    Std_BA, dataset_names, method_columns);

MacroF1Table = make_dataset_table( ...
    Mean_F1, dataset_names, method_columns);

MacroF1StdTable = make_dataset_table( ...
    Std_F1, dataset_names, method_columns);

BrierTable = make_dataset_table( ...
    Mean_Brier, dataset_names, method_columns);

BrierStdTable = make_dataset_table( ...
    Std_Brier, dataset_names, method_columns);

%% 11.3 Adaptive-selection and runtime tables

ClusterTable = make_dataset_table( ...
    Mean_C, dataset_names, method_columns);

ClusterStdTable = make_dataset_table( ...
    Std_C, dataset_names, method_columns);

CompressionTable = make_dataset_table( ...
    Mean_Compression, dataset_names, method_columns);

RuntimeTable = make_dataset_table( ...
    Mean_TIME*1000, dataset_names, method_columns);

RuntimeStdTable = make_dataset_table( ...
    Std_TIME*1000, dataset_names, method_columns);

SelectionTimeTable = make_dataset_table( ...
    Mean_Selection_Time*1000, dataset_names, method_columns);

RefitTimeTable = make_dataset_table( ...
    Mean_Refit_Time*1000, dataset_names, method_columns);

WeightTimeTable = make_dataset_table( ...
    Mean_Weight_Time*1000, dataset_names, method_columns);

InnerAccuracyTable = make_dataset_table( ...
    Mean_Inner_ACC, dataset_names, method_columns);

CandidateTable = make_dataset_table( ...
    Mean_Candidate_Count, dataset_names, method_columns);

%% 11.4 Ranking tables

AccuracyRankTable = make_dataset_table( ...
    Ranks_ACC, dataset_names, method_columns);

AccuracyRankTable = [
    AccuracyRankTable;
    make_dataset_table( ...
        Average_Rank_ACC, "Average Rank", method_columns)
];

BrierRankTable = make_dataset_table( ...
    Ranks_Brier, dataset_names, method_columns);

BrierRankTable = [
    BrierRankTable;
    make_dataset_table( ...
        Average_Rank_Brier, "Average Rank", method_columns)
];

%% 11.5 Reliability and weight diagnostics

num_rows = num_datasets*num_methods;

DiagnosisDataset = strings(num_rows, 1);
DiagnosisMethod = strings(num_rows, 1);

DiagnosisEntropy = zeros(num_rows, 1);
DiagnosisEffective = zeros(num_rows, 1);

DiagnosisTop1 = zeros(num_rows, 1);
DiagnosisTop3 = zeros(num_rows, 1);
DiagnosisTop5 = zeros(num_rows, 1);

DiagnosisResub = nan(num_rows, 1);
DiagnosisOOF = nan(num_rows, 1);
DiagnosisOOFBA = nan(num_rows, 1);
DiagnosisGap = nan(num_rows, 1);

row = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        row = row+1;

        DiagnosisDataset(row) = dataset_names(ds);
        DiagnosisMethod(row) = weight_modes{m};

        DiagnosisEntropy(row) = Mean_Entropy(ds, m);

        DiagnosisEffective(row) = ...
            Mean_Effective_Features(ds, m);

        DiagnosisTop1(row) = Mean_Top1(ds, m);
        DiagnosisTop3(row) = Mean_Top3(ds, m);
        DiagnosisTop5(row) = Mean_Top5(ds, m);

        DiagnosisResub(row) = Mean_Resub_ACC(ds, m);

        DiagnosisOOF(row) = Mean_OOF_ACC(ds, m);

        DiagnosisOOFBA(row) = Mean_OOF_BA(ds, m);

        DiagnosisGap(row) = Mean_Resub_OOF_Gap(ds, m);

    end

end

WeightDiagnosisTable = table( ...
    DiagnosisDataset, DiagnosisMethod, ...
    DiagnosisEntropy, DiagnosisEffective, ...
    DiagnosisTop1, DiagnosisTop3, DiagnosisTop5, ...
    DiagnosisResub, DiagnosisOOF, ...
    DiagnosisOOFBA, DiagnosisGap, ...
    'VariableNames', {
    'Dataset'
    'Configuration'
    'Normalized_Weight_Entropy'
    'Effective_Feature_Number'
    'Top1_Weight_Percent'
    'Top3_Weight_Percent'
    'Top5_Weight_Percent'
    'Mean_Resubstitution_Accuracy'
    'Mean_OOF_Accuracy'
    'Mean_OOF_Balanced_Accuracy'
    'Resub_OOF_Gap'
    });

%% 11.6 Performance differences relative to W0

AccuracyGain = Mean_ACC-Mean_ACC(:, 1);

BrierReduction = Mean_Brier(:, 1)-Mean_Brier;

BAGain = Mean_BA-Mean_BA(:, 1);

AccuracyGainTable = make_dataset_table( ...
    AccuracyGain, dataset_names, method_columns);

BrierReductionTable = make_dataset_table( ...
    BrierReduction, dataset_names, method_columns);

BAGainTable = make_dataset_table( ...
    BAGain, dataset_names, method_columns);

%% 11.7 Dataset information

DatasetTable = table( ...
    dataset_names, ...
    dataset_info(:, 1), ...
    dataset_info(:, 2), ...
    dataset_info(:, 3), ...
    'VariableNames', {
    'Dataset'
    'Samples'
    'Features'
    'Classes'
    });

%% ================================================================
% 12. Detailed Fold-Level Audit
%% ================================================================

num_audit = prod(dims);

AuditDataset = strings(num_audit, 1);
AuditMethod = strings(num_audit, 1);

AuditRun = zeros(num_audit, 1);
AuditFold = zeros(num_audit, 1);

AuditOuterSeed = zeros(num_audit, 1);
AuditInnerSeed = zeros(num_audit, 1);
AuditReliabilitySeed = zeros(num_audit, 1);

AuditOuterTrain = zeros(num_audit, 1);
AuditOuterTest = zeros(num_audit, 1);

AuditOOFFolds = zeros(num_audit, 1);

AuditValidationUsed = false(num_audit, 1);
AuditPassed = false(num_audit, 1);

AuditInnerEvalTotal = zeros(num_audit, 1);

AuditSelectedC = zeros(num_audit, 1);
AuditInnerACC = nan(num_audit, 1);
AuditTestACC = nan(num_audit, 1);
AuditBrier = nan(num_audit, 1);

AuditTime = nan(num_audit, 1);
AuditWeightTime = nan(num_audit, 1);

row = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        for run = 1:num_runs

            for fold = 1:Kfold

                row = row+1;

                v = all_validation{ds, m, run, fold};

                AuditDataset(row) = dataset_names(ds);
                AuditMethod(row) = weight_modes{m};

                AuditRun(row) = run;
                AuditFold(row) = fold;

                AuditOuterSeed(row) = run_seeds(run);

                AuditInnerSeed(row) = v.inner_seed;

                AuditReliabilitySeed(row) = ...
                    v.inner_seed + reliability_seed_offset;

                AuditOuterTrain(row) = ...
                    numel(all_outer_train{ds, run, fold});

                AuditOuterTest(row) = ...
                    numel(all_outer_test{ds, run, fold});

                AuditOOFFolds(row) = ...
                    OOF_FOLDS(ds, m, run, fold);

                AuditValidationUsed(row) = v.used;

                AuditPassed(row) = ...
                    AUDIT_PASS(ds, m, run, fold);

                AuditInnerEvalTotal(row) = ...
                    sum(v.eval_size(:));

                AuditSelectedC(row) = ...
                    SELECTED_C(ds, m, run, fold);

                AuditInnerACC(row) = ...
                    INNER_ACC(ds, m, run, fold)*100;

                AuditTestACC(row) = ...
                    ACC(ds, m, run, fold)*100;

                AuditBrier(row) = ...
                    BRIER(ds, m, run, fold);

                AuditTime(row) = ...
                    TIME(ds, m, run, fold)*1000;

                AuditWeightTime(row) = ...
                    WEIGHT_TIME(ds, m, run, fold)*1000;

            end

        end

    end

end

ValidationAudit = table( ...
    AuditDataset, AuditMethod, ...
    AuditRun, AuditFold, ...
    AuditOuterSeed, AuditInnerSeed, ...
    AuditReliabilitySeed, ...
    AuditOuterTrain, AuditOuterTest, ...
    AuditOOFFolds, ...
    AuditValidationUsed, AuditPassed, ...
    AuditInnerEvalTotal, ...
    AuditSelectedC, AuditInnerACC, ...
    AuditTestACC, AuditBrier, ...
    AuditTime, AuditWeightTime, ...
    'VariableNames', {
    'Dataset'
    'Configuration'
    'Run'
    'Fold'
    'Outer_Seed'
    'Inner_Seed'
    'Reliability_Seed'
    'Outer_Train_Size'
    'Outer_Test_Size'
    'Final_OOF_Folds'
    'Nested_Validation_Used'
    'Index_Audit_Passed'
    'Total_Inner_Evaluation_Size'
    'Selected_c'
    'Inner_Accuracy_Percent'
    'Test_Accuracy_Percent'
    'Brier_Score'
    'Runtime_ms'
    'Weight_Estimation_ms'
    });

%% ================================================================
% 13. Export Excel Results
%% ================================================================

if isfile(output_file)
    delete(output_file);
end

result_tables = {
    OverallSummary,          'Overall Summary';
    AccuracyTable,           'Accuracy';
    MeanAccuracyTable,       'Mean Accuracy';
    StdAccuracyTable,        'Std Accuracy';
    BalancedAccuracyTable,   'Balanced Accuracy';
    BalancedAccuracyStdTable,'Balanced Accuracy SD';
    MacroF1Table,            'Macro F1';
    MacroF1StdTable,         'Macro F1 SD';
    BrierTable,              'Brier Score';
    BrierStdTable,           'Brier SD';
    ClusterTable,            'Selected c';
    ClusterStdTable,         'Selected c SD';
    CompressionTable,        'Compression Ratio';
    RuntimeTable,            'Runtime ms';
    RuntimeStdTable,         'Runtime SD ms';
    SelectionTimeTable,      'Selection Time ms';
    RefitTimeTable,          'Refit Time ms';
    WeightTimeTable,         'Weight Time ms';
    InnerAccuracyTable,      'Inner Accuracy';
    CandidateTable,          'Candidate Count';
    AccuracyRankTable,       'Accuracy Ranks';
    BrierRankTable,          'Brier Ranks';
    GlobalTests,             'Global Tests';
    Pairwise_ACC,            'Planned Accuracy Tests';
    Pairwise_Brier,          'Planned Brier Tests';
    Baseline_ACC,            'Baseline Accuracy Tests';
    Baseline_Brier,          'Baseline Brier Tests';
    WeightDiagnosisTable,    'Weight Diagnosis';
    AccuracyGainTable,       'Accuracy Gain vs W0';
    BrierReductionTable,     'Brier Reduction vs W0';
    BAGainTable,             'BA Gain vs W0';
    DatasetTable,            'Dataset Information';
    ValidationAudit,         'Validation Audit'
};

for i = 1:size(result_tables, 1)

    writetable( ...
        result_tables{i, 1}, ...
        output_file, ...
        'Sheet', result_tables{i, 2});

end

%% 13.1 Export run-level accuracy and feature-level diagnostics

for ds = 1:num_datasets

    short_name = char(dataset_names(ds));

    run_acc = reshape( ...
        Run_ACC(ds, :, :), num_methods, num_runs).';

    RunTable = array2table( ...
        run_acc, 'VariableNames', method_columns);

    RunTable = addvars(RunTable, ...
        (1:num_runs).', ...
        'Before', 1, ...
        'NewVariableNames', 'Run');

    writetable(RunTable, output_file, ...
        'Sheet', ['Runs_' short_name]);

    %% Mean feature-level weights

    d = dataset_info(ds, 2);

    F = all_feature_weights{ds};

    A = all_alpha{ds};

    QR = all_Q_raw{ds};

    QN = all_Q_normalized{ds};

    W_mean = reshape( ...
        mean(mean(F, 1), 2), num_methods, d).';

    A_mean = reshape( ...
        mean(mean(A, 1), 2), num_methods, d).';

    QR_mean = reshape( ...
        mean(mean(QR, 1), 2), num_methods, d).';

    QN_mean = reshape( ...
        mean(mean(QN, 1), 2), num_methods, d).';

    FeatureTable = table((1:d).', ...
        'VariableNames', {'Feature'});

    for m = 1:num_methods

        tag = weight_modes{m};

        FeatureTable.([tag '_Weight']) = W_mean(:, m);

        FeatureTable.([tag '_Alpha']) = A_mean(:, m);

        FeatureTable.([tag '_QRaw']) = QR_mean(:, m);

        FeatureTable.([tag '_QNorm']) = QN_mean(:, m);

    end

    % W1-W4 share the same OOF reliability estimation.
    % Use W1 to report the common diagnostic quantities.

    R = all_resub_accuracy{ds};
    O = all_oof_accuracy{ds};
    B = all_oof_balanced_accuracy{ds};

    resub_mean = reshape( ...
        mean(mean(R(:, :, 2, :), 1), 2), d, 1);

    oof_mean = reshape( ...
        mean(mean(O(:, :, 2, :), 1), 2), d, 1);

    oof_ba_mean = reshape( ...
        mean(mean(B(:, :, 2, :), 1), 2), d, 1);

    FeatureTable.Resub_Accuracy = resub_mean*100;

    FeatureTable.OOF_Accuracy = oof_mean*100;

    FeatureTable.OOF_Balanced_Accuracy = oof_ba_mean*100;

    FeatureTable.Resub_OOF_Gap = ...
        (resub_mean-oof_mean)*100;

    writetable(FeatureTable, output_file, ...
        'Sheet', ['Features_' short_name]);

end

%% 13.2 Export confusion matrices for key datasets

diagnostic_datasets = {'Soybean', 'Balance', 'Haberman'};

for i = 1:numel(diagnostic_datasets)

    ds = find(strcmp( ...
        datasets(:, 1), diagnostic_datasets{i}), 1);

    if isempty(ds)
        continue;
    end

    K = datasets{ds, 3};

    classes = all_class_names{ds};

    for m = 1:num_methods

        C = Confusion{ds, m};

        CN = 100*C./max(sum(C, 2), 1);

        CT = array2table(CN, ...
            'VariableNames', ...
            cellstr(compose("Pred_%d", 1:K)));

        CT = addvars(CT, string(classes(:)), ...
            'Before', 1, ...
            'NewVariableNames', 'TrueClass');

        sheet = sprintf('CM_%s_%s', ...
            diagnostic_datasets{i}, weight_modes{m});

        writetable(CT, output_file, 'Sheet', sheet);

        sheet = sprintf('Metrics_%s_%s', ...
            diagnostic_datasets{i}, weight_modes{m});

        writetable(ClassMetrics{ds, m}, ...
            output_file, 'Sheet', sheet);

    end

end

%% 13.3 Reproducibility information

Settings = table( ...
    [
        "Number of runs"
        "Outer folds"
        "Inner folds"
        "Requested OOF folds"
        "Base seed"
        "First run seed"
        "Last run seed"
        "Maximum evaluation samples"
        "Coarse search anchors"
        "Fine search radius"
        "Inner seed offset"
        "Reliability seed offset"
        "Correlation measure"
        "Linkage method"
        "BPA generation"
        "MI bins"
        "Algorithm path"
    ], ...
    [
        string(num_runs)
        string(Kfold)
        string(inner_opts.inner_folds)
        string(inner_opts.reliability_folds)
        string(base_seed)
        string(run_seeds(1))
        string(run_seeds(end))
        string(inner_opts.max_eval_samples)
        string(inner_opts.num_coarse_steps)
        string(inner_opts.fine_radius)
        string(inner_seed_offset)
        string(reliability_seed_offset)
        "Kendall"
        "Average"
        "Gaussian_BPA"
        "10"
        string(which('ClusterCompress_Nested_Weight'))
    ], ...
    'VariableNames', {'Setting', 'Value'});

writetable(Settings, output_file, ...
    'Sheet', 'Reproducibility');

%% ================================================================
% 14. Save Complete MAT Results
%% ================================================================

save(mat_file, ...
    'datasets', ...
    'weight_modes', 'method_names', ...
    'num_runs', 'Kfold', ...
    'base_seed', 'run_seeds', ...
    'inner_opts', ...
    'inner_seed_offset', ...
    'reliability_seed_offset', ...
    'dataset_info', ...
    'ACC', 'BRIER', 'TIME', ...
    'SELECTED_C', 'COMPRESSION', ...
    'INNER_ACC', ...
    'SELECTION_TIME', 'REFIT_TIME', ...
    'WEIGHT_TIME', 'CANDIDATE_COUNT', ...
    'WEIGHT_ENTROPY', ...
    'EFFECTIVE_FEATURES', ...
    'TOP1_WEIGHT', 'TOP3_WEIGHT', 'TOP5_WEIGHT', ...
    'RESUB_ACC', 'OOF_ACC', 'OOF_BA', ...
    'RESUB_OOF_GAP', 'OOF_FOLDS', ...
    'COMMON_TIME', 'AUDIT_PASS', ...
    'Run_ACC', 'Run_Brier', 'Run_TIME', ...
    'Run_BA', 'Run_F1', ...
    'Mean_ACC', 'Std_ACC', ...
    'Mean_BA', 'Std_BA', ...
    'Mean_F1', 'Std_F1', ...
    'Mean_Brier', 'Std_Brier', ...
    'Mean_TIME', 'Std_TIME', ...
    'Mean_C', 'Std_C', ...
    'Mean_Compression', ...
    'Mean_Inner_ACC', ...
    'Mean_Selection_Time', ...
    'Mean_Refit_Time', ...
    'Mean_Weight_Time', ...
    'Mean_Candidate_Count', ...
    'Mean_Entropy', ...
    'Mean_Effective_Features', ...
    'Mean_Top1', 'Mean_Top3', 'Mean_Top5', ...
    'Mean_Resub_ACC', 'Mean_OOF_ACC', ...
    'Mean_OOF_BA', 'Mean_Resub_OOF_Gap', ...
    'Ranks_ACC', 'Ranks_Brier', ...
    'Average_Rank_ACC', 'Average_Rank_Brier', ...
    'all_predictions', ...
    'all_probabilities', ...
    'all_labels', ...
    'all_class_names', ...
    'all_feature_weights', ...
    'all_alpha', ...
    'all_Q_raw', ...
    'all_Q_normalized', ...
    'all_resub_accuracy', ...
    'all_oof_accuracy', ...
    'all_oof_balanced_accuracy', ...
    'all_validation', ...
    'all_outer_train', ...
    'all_outer_test', ...
    'all_fold_assignment', ...
    'Confusion', 'ClassMetrics', ...
    'OverallSummary', ...
    'WeightDiagnosisTable', ...
    'GlobalTests', ...
    'Pairwise_ACC', 'Pairwise_Brier', ...
    'Baseline_ACC', 'Baseline_Brier', ...
    'ValidationAudit', 'Settings', ...
    '-v7.3');

%% ================================================================
% 15. Publication-Ready PDF Figures
%
% Times New Roman; no internal titles.
% All figures are exported as vector PDF.
%% ================================================================

colors = [
    0.45, 0.45, 0.45;
    0.30, 0.55, 0.75;
    0.25, 0.65, 0.50;
    0.85, 0.55, 0.25;
    0.65, 0.35, 0.55
];

%% 15.1 Classification accuracy

fig1 = figure('Color', 'w', ...
    'Position', [100, 100, 1250, 650]);

tl1 = tiledlayout(fig1, 2, 1, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

% Absolute accuracy.

ax1 = nexttile(tl1);

b = bar(ax1, Mean_ACC, 'grouped');

for m = 1:num_methods
    b(m).FaceColor = colors(m, :);
end

ylabel(ax1, 'Accuracy (%)');

ylim(ax1, [0, 105]);

set(ax1, ...
    'XTick', 1:num_datasets, ...
    'XTickLabel', dataset_names, ...
    'XTickLabelRotation', 20, ...
    'FontName', 'Times New Roman', ...
    'FontSize', 12);

legend(ax1, weight_modes, ...
    'Location', 'northoutside', ...
    'Orientation', 'horizontal', ...
    'FontName', 'Times New Roman');

grid(ax1, 'on');

% Accuracy differences relative to W0.

ax2 = nexttile(tl1);

b = bar(ax2, AccuracyGain(:, 2:end), 'grouped');

for m = 1:num_methods-1
    b(m).FaceColor = colors(m+1, :);
end

hold(ax2, 'on');

yline(ax2, 0, 'k--');

ylabel(ax2, 'Accuracy Gain (pp)');

xlabel(ax2, 'Dataset');

set(ax2, ...
    'XTick', 1:num_datasets, ...
    'XTickLabel', dataset_names, ...
    'XTickLabelRotation', 20, ...
    'FontName', 'Times New Roman', ...
    'FontSize', 12);

legend(ax2, weight_modes(2:end), ...
    'Location', 'northoutside', ...
    'Orientation', 'horizontal', ...
    'FontName', 'Times New Roman');

grid(ax2, 'on');

exportgraphics(fig1, accuracy_pdf, ...
    'ContentType', 'vector');

%% 15.2 Brier score comparison

fig2 = figure('Color', 'w', ...
    'Position', [100, 100, 1250, 520]);

ax = axes(fig2);

b = bar(ax, Mean_Brier, 'grouped');

for m = 1:num_methods
    b(m).FaceColor = colors(m, :);
end

ylabel(ax, 'Brier Score');
xlabel(ax, 'Dataset');

set(ax, ...
    'XTick', 1:num_datasets, ...
    'XTickLabel', dataset_names, ...
    'XTickLabelRotation', 20, ...
    'FontName', 'Times New Roman', ...
    'FontSize', 12);

legend(ax, weight_modes, ...
    'Location', 'northoutside', ...
    'Orientation', 'horizontal', ...
    'FontName', 'Times New Roman');

grid(ax, 'on');

exportgraphics(fig2, brier_pdf, ...
    'ContentType', 'vector');

%% 15.3 Feature weight diagnosis for key datasets

focus_names = {'Soybean', 'Balance', 'Haberman'};

focus_ids = [];

for i = 1:numel(focus_names)

    idx = find(strcmp(datasets(:, 1), focus_names{i}), 1);

    if ~isempty(idx)
        focus_ids(end+1) = idx;
    end

end

if isempty(focus_ids)
    focus_ids = 1;
end

fig3 = figure('Color', 'w', ...
    'Position', [100, 100, 1200, 330*numel(focus_ids)]);

tl3 = tiledlayout(fig3, numel(focus_ids), 1, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

for i = 1:numel(focus_ids)

    ds = focus_ids(i);

    d = dataset_info(ds, 2);

    F = all_feature_weights{ds};

    W_mean = reshape( ...
        mean(mean(F, 1), 2), num_methods, d).';

    ax = nexttile(tl3);

    b = bar(ax, 1:d, W_mean, 'grouped');

    for m = 1:num_methods
        b(m).FaceColor = colors(m, :);
    end

    ylabel(ax, 'Normalized Weight');

    xlabel(ax, sprintf('Feature Index (%s)', ...
        datasets{ds, 1}));

    xlim(ax, [0.5, d+0.5]);

    set(ax, ...
        'FontName', 'Times New Roman', ...
        'FontSize', 12);

    grid(ax, 'on');

    if i == 1

        legend(ax, weight_modes, ...
            'Location', 'northoutside', ...
            'Orientation', 'horizontal', ...
            'FontName', 'Times New Roman');

    end

end

exportgraphics(fig3, diagnosis_pdf, ...
    'ContentType', 'vector');

%% ================================================================
% 16. Final Console Summary
%% ================================================================

fprintf('\n\n============================================================\n');
fprintf('FINAL WEIGHTING COMPARISON\n');
fprintf('============================================================\n');

disp(OverallSummary);

fprintf('\nGlobal statistical tests:\n');

disp(GlobalTests);

fprintf('\nPlanned Accuracy Comparisons:\n');

disp(Pairwise_ACC);

fprintf('\nAccuracy Comparisons against W0:\n');

disp(Baseline_ACC);

fprintf('\nPlanned Brier Score Comparisons:\n');

disp(Pairwise_Brier);

%% Reliability estimation gap

fprintf('\nMean Resubstitution-OOF Accuracy Gap:\n');

GapTable = table( ...
    dataset_names, ...
    Mean_Resub_ACC(:, 2), ...
    Mean_OOF_ACC(:, 2), ...
    Mean_Resub_OOF_Gap(:, 2), ...
    'VariableNames', {
    'Dataset'
    'Resubstitution_Accuracy'
    'OOF_Accuracy'
    'Difference_pp'
    });

disp(GapTable);

%% Focus datasets

fprintf('\nKey Dataset Results:\n');

for i = 1:numel(focus_ids)

    ds = focus_ids(i);

    fprintf('\n%s\n', datasets{ds, 1});

    FocusTable = table( ...
        string(weight_modes), ...
        Mean_ACC(ds, :).', ...
        Mean_BA(ds, :).', ...
        Mean_Brier(ds, :).', ...
        Mean_C(ds, :).', ...
        Mean_Effective_Features(ds, :).', ...
        Mean_Top1(ds, :).', ...
        'VariableNames', {
        'Configuration'
        'Accuracy'
        'Balanced_Accuracy'
        'Brier'
        'Selected_c'
        'Effective_Features'
        'Top1_Weight_Percent'
        });

    disp(FocusTable);

end

%% Best configurations according to descriptive metrics

[best_acc, idx_acc] = max(mean(Mean_ACC, 1));

[best_brier, idx_brier] = min(mean(Mean_Brier, 1));

[best_rank, idx_rank] = min(Average_Rank_ACC);

fprintf('\nBest mean accuracy : %s | %.4f%%\n', ...
    weight_modes{idx_acc}, best_acc);

fprintf('Best mean Brier    : %s | %.6f\n', ...
    weight_modes{idx_brier}, best_brier);

fprintf('Best accuracy rank : %s | %.4f\n', ...
    weight_modes{idx_rank}, best_rank);

fprintf('\nValidation index audits: %d/%d passed.\n', ...
    sum(AUDIT_PASS(:)), numel(AUDIT_PASS));

fprintf('\n============================================================\n');
fprintf('Experiment completed successfully.\n');
fprintf('============================================================\n');
fprintf('Excel     : %s\n', output_file);
fprintf('MAT       : %s\n', mat_file);
fprintf('Accuracy  : %s\n', accuracy_pdf);
fprintf('Brier     : %s\n', brier_pdf);
fprintf('Diagnosis : %s\n', diagnosis_pdf);
fprintf('============================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Dataset Loading

function [X, y, classes] = load_dataset(filename, K)

    assert(isfile(filename), ...
        'Dataset file not found: %s', filename);

    T = readtable(filename);

    [N, n_cols] = size(T);

    d = n_cols-1;

    assert(d >= 1, ...
        'No feature columns detected.');

    X = zeros(N, d);

    for f = 1:d

        col = T{:, f};

        if isnumeric(col) || islogical(col)

            X(:, f) = double(col);

        else

            X(:, f) = str2double(string(col));

        end

    end

    assert(all(isfinite(X(:))), ...
        'Dataset contains missing or nonnumeric features: %s', ...
        filename);

    y_cat = categorical(T{:, end});

    assert(~any(isundefined(y_cat)), ...
        'Missing class labels: %s', filename);

    classes = categories(y_cat);

    assert(numel(classes) == K, ...
        'Configured and detected class counts differ.');

    y = double(y_cat);

    y = y(:);

end


%% 2. Gaussian Parameter Estimation

function [means, stds] = estimate_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);
    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        assert(~isempty(Xk), ...
            'Class %d is absent from fitting data.', k);

        means(k, :) = mean(Xk, 1);

        stds(k, :) = std(Xk, 0, 1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% 3. Shared Test BPA Generation

function CBPA_all = generate_bpas(X, means, stds, K)

    [N, d] = size(X);

    nF = 2^K-1;

    CBPA_all = cell(N, 1);

    for i = 1:N

        CBPA = zeros(d, nF);

        for f = 1:d

            scores = zeros(1, K);

            for k = 1:K

                scores(k) = normpdf( ...
                    X(i, f), ...
                    means(k, f), ...
                    stds(k, f));

            end

            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12

                probs = ones(1, K)/K;

            else

                probs = scores/s;

            end

            m = Gaussian_BPA(K, probs);

            CBPA(f, :) = normalize_bba(m);

        end

        CBPA_all{i} = CBPA;

    end

end


%% 4. Dempster Fusion and Prediction

function [pred, betP] = fuse_and_predict(M, K, PPT)

    assert(~isempty(M), ...
        'Empty evidence matrix.');

    m = M(1, :);

    for q = 2:size(M, 1)

        m = DS_matrix_combination( ...
            K, m, M(q, :));

    end

    m = normalize_bba(m);

    betP = m*PPT;

    [~, pred] = max(betP);

end


%% 5. Pignistic Probability Transformation

function PPT = build_ppt(K)

    PPT = zeros(2^K-1, K);

    idx = 1;

    for card = 1:K

        subsets = nchoosek(1:K, card);

        for i = 1:size(subsets, 1)

            PPT(idx, subsets(i, :)) = 1/card;

            idx = idx+1;

        end

    end

end


%% 6. BPA Normalization

function m = normalize_bba(m)

    m = max(m(:).', 0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end


%% 7. Balanced Accuracy and Macro-F1

function [BA, MacroF1] = classification_metrics(C)

    TP = diag(C);

    precision = TP./max(sum(C, 1).', 1);

    recall = TP./max(sum(C, 2), 1);

    f1 = 2*precision.*recall./ ...
        max(precision+recall, eps);

    BA = mean(recall);

    MacroF1 = mean(f1);

end


%% 8. Aggregate Fold-Level Metrics

function result = aggregate_folds(A)

    [D, M, ~, ~] = size(A);

    result = nan(D, M);

    for ds = 1:D

        for m = 1:M

            v = reshape(A(ds, m, :, :), [], 1);

            result(ds, m) = mean(v, 'omitnan');

        end

    end

end


function result = aggregate_fold_std(A)

    [D, M, ~, ~] = size(A);

    result = nan(D, M);

    for ds = 1:D

        for m = 1:M

            v = reshape(A(ds, m, :, :), [], 1);

            result(ds, m) = std(v, 0, 'omitnan');

        end

    end

end


%% 9. Construct Dataset Table

function T = make_dataset_table(A, dataset_names, methods)

    T = array2table(A, ...
        'VariableNames', methods);

    T = addvars(T, ...
        string(dataset_names(:)), ...
        'Before', 1, ...
        'NewVariableNames', 'Dataset');

end


%% 10. Friedman and Iman-Davenport Tests

function [p, Q, F, p_ID] = friedman_analysis(A)

    [N, M] = size(A);

    [p, tbl, ~] = friedman(A, 1, 'off');

    Q = tbl{2, 5};

    denominator = N*(M-1)-Q;

    if ~isfinite(Q)

        F = NaN;
        p_ID = NaN;

    elseif denominator <= 1e-12

        F = Inf;
        p_ID = 0;

    else

        F = (N-1)*Q/denominator;

        df1 = M-1;

        df2 = (M-1)*(N-1);

        p_ID = fcdf(F, df1, df2, 'upper');

    end

end


%% 11. Planned Wilcoxon-Holm Comparisons
%
% Positive Improvement always indicates that the second
% configuration performs better than the first.

function T = pairwise_analysis( ...
    A, pairs, method_names, higher_is_better)

    n_pairs = size(pairs, 1);

    Reference = strings(n_pairs, 1);
    Alternative = strings(n_pairs, 1);

    Improvement = zeros(n_pairs, 1);

    Wins = zeros(n_pairs, 1);
    Ties = zeros(n_pairs, 1);
    Losses = zeros(n_pairs, 1);

    RawP = nan(n_pairs, 1);

    for i = 1:n_pairs

        a = pairs(i, 1);
        b = pairs(i, 2);

        Reference(i) = method_names{a};
        Alternative(i) = method_names{b};

        if higher_is_better

            diff = A(:, b)-A(:, a);

        else

            diff = A(:, a)-A(:, b);

        end

        diff = diff(isfinite(diff));

        % Remove floating-point near-zero differences.

        diff(abs(diff) <= 1e-10) = 0;

        Improvement(i) = mean(diff);

        Wins(i) = sum(diff > 0);
        Ties(i) = sum(diff == 0);
        Losses(i) = sum(diff < 0);

        if numel(diff) < 2

            RawP(i) = NaN;

        elseif all(diff == 0)

            RawP(i) = 1;

        else

            RawP(i) = signrank(diff, 0, ...
                'method', 'exact', ...
                'tail', 'both');

        end

    end

    HolmP = holm_adjust(RawP);

    Significant = HolmP < 0.05;

    T = table( ...
        Reference, Alternative, ...
        Improvement, Wins, Ties, Losses, ...
        RawP, HolmP, Significant, ...
        'VariableNames', {
        'Reference'
        'Alternative'
        'Mean_Improvement'
        'Wins'
        'Ties'
        'Losses'
        'Wilcoxon_p'
        'Holm_Adjusted_p'
        'Significant'
        });

end


%% 12. Holm Multiple-Comparison Correction

function adjusted = holm_adjust(p)

    adjusted = nan(size(p));

    valid_idx = find(isfinite(p));

    if isempty(valid_idx)
        return;
    end

    valid_p = p(valid_idx);

    [sorted_p, order] = sort(valid_p);

    M = numel(sorted_p);

    corrected = zeros(M, 1);

    for i = 1:M

        corrected(i) = ...
            min(1, (M-i+1)*sorted_p(i));

        if i > 1

            corrected(i) = max( ...
                corrected(i), corrected(i-1));

        end

    end

    adjusted(valid_idx(order)) = corrected;

end


%% ================================================================
% 13. Nested Validation and OOF Index Audit
%% ================================================================

function v = audit_validation( ...
    model, y_train, outer_train, outer_test, opts)

    v = model.validation;

    N = numel(outer_train);

    L = opts.inner_folds;

    assert(isempty(intersect(outer_train, outer_test)), ...
        'Outer training/test overlap.');

    assert(strcmp(v.method, 'nested-cross-validation'), ...
        'Unexpected validation protocol.');

    %% Audit final reliability estimation

    audit_oof( ...
        model.weight_diagnostics, ...
        N, y_train, opts);

    if ~v.used

        assert(model.c_max == 1, ...
            'Nested validation unexpectedly absent.');

        v.index_audit_passed = true;

        return;

    end

    assert(numel(v.inner_train_indices) == L && ...
           numel(v.inner_val_indices) == L && ...
           numel(v.eval_indices) == L && ...
           numel(v.inner_weight_diagnostics) == L, ...
        'Incorrect number of inner-fold records.');

    validation_frequency = zeros(N, 1);

    v.inner_train_global_indices = cell(L, 1);
    v.inner_val_global_indices = cell(L, 1);
    v.eval_global_indices = cell(L, 1);

    for l = 1:L

        tr = v.inner_train_indices{l}(:);

        va = v.inner_val_indices{l}(:);

        ev = v.eval_indices{l}(:);

        check_indices(tr, N);
        check_indices(va, N);
        check_indices(ev, N);

        assert(isempty(intersect(tr, va)), ...
            'Inner training/validation overlap.');

        assert(numel(union(tr, va)) == N, ...
            'Incomplete inner partition.');

        assert(all(ismember(ev, va)), ...
            'Evaluation samples outside validation.');

        assert(numel(ev) <= opts.max_eval_samples, ...
            'Inner evaluation sample limit exceeded.');

        assert(v.inner_train_size(l) == numel(tr) && ...
               v.inner_val_size(l) == numel(va) && ...
               v.eval_size(l) == numel(ev), ...
            'Inconsistent inner sample counts.');

        tr_global = outer_train(tr);

        va_global = outer_train(va);

        ev_global = outer_train(ev);

        assert(isempty(intersect(tr_global, outer_test)), ...
            'Outer test samples entered inner training.');

        assert(isempty(intersect(va_global, outer_test)), ...
            'Outer test samples entered inner validation.');

        assert(isempty(intersect(ev_global, outer_test)), ...
            'Outer test samples entered candidate evaluation.');

        %% Audit Level-3 OOF reliability estimation
        % OOF assignments must correspond exclusively to the
        % current Level-2 fitting subset.

        audit_oof( ...
            v.inner_weight_diagnostics{l}, ...
            numel(tr), y_train(tr), opts);

        v.inner_train_global_indices{l} = tr_global;

        v.inner_val_global_indices{l} = va_global;

        v.eval_global_indices{l} = ev_global;

        validation_frequency(va) = ...
            validation_frequency(va)+1;

    end

    assert(all(validation_frequency == 1), ...
        'Inner validation folds are not disjoint and exhaustive.');

    v.index_audit_passed = true;

end


%% 14. OOF Assignment Audit

function audit_oof(info, N, y, opts)

    if strcmp(info.weight_mode, 'W0')

        assert(info.actual_oof_folds == 0, ...
            'W0 unexpectedly executed OOF estimation.');

        assert(isempty(info.oof_assignment), ...
            'W0 unexpectedly contains OOF assignments.');

        return;

    end

    counts = accumarray(y(:), 1);

    expected_L = min( ...
        opts.reliability_folds, min(counts));

    L = info.actual_oof_folds;

    assignment = info.oof_assignment(:);

    assert(L >= 2 && L == expected_L, ...
        'Incorrect number of reliability folds.');

    assert(numel(assignment) == N, ...
        'OOF assignment size mismatch.');

    assert(all(ismember(assignment, 1:L)), ...
        'Invalid OOF fold assignments.');

    for l = 1:L

        tr = assignment ~= l;

        va = assignment == l;

        assert(any(tr) && any(va), ...
            'Empty reliability fitting/evaluation subset.');

        assert(~any(tr & va), ...
            'OOF training/evaluation overlap.');

        assert(numel(unique(y(tr))) == ...
               numel(unique(y)), ...
            'A class is missing from an OOF fitting subset.');

    end

    assert(all(isfinite(info.oof_accuracy)), ...
        'Invalid OOF accuracy.');

    assert(all(isfinite(info.oof_balanced_accuracy)), ...
        'Invalid OOF balanced accuracy.');

end


%% 15. Verify Shared OOF Predictions

function check_shared_oof(reference, current)

    assert( ...
        reference.actual_oof_folds == current.actual_oof_folds, ...
        'Methods use different numbers of OOF folds.');

    assert(isequal( ...
        reference.oof_assignment, current.oof_assignment), ...
        'Methods use different reliability partitions.');

    assert(isequaln( ...
        reference.oof_accuracy, current.oof_accuracy), ...
        'Methods have inconsistent OOF accuracy.');

    assert(isequaln( ...
        reference.oof_balanced_accuracy, ...
        current.oof_balanced_accuracy), ...
        'Methods have inconsistent OOF balanced accuracy.');

end


%% 16. Validate Local Indices

function check_indices(idx, N)

    assert(isnumeric(idx) && ~isempty(idx), ...
        'Empty or invalid local indices.');

    assert(all(isfinite(idx)), ...
        'Nonfinite local indices.');

    assert(all(idx == floor(idx)), ...
        'Noninteger local indices.');

    assert(all(idx >= 1 & idx <= N), ...
        'Local indices exceed fitting data size.');

    assert(numel(unique(idx)) == numel(idx), ...
        'Duplicate local indices.');

end