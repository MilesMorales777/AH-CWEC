%% ================================================================
% Experiment 3: Comparative Study
%
% AH-CWEC:
%   OOF Balanced Accuracy + Mutual Information
%   Kendall correlation + Average linkage
%   Nested CV + Coarse-to-Fine Search
%
% Protocol:
%   20 runs x 5-fold stratified CV
%   Seeds: 2026,...,2045
%
% Compared methods: 16
% Datasets: 10
%% ================================================================

clc;
clear;
close all;

%% ================================================================
% 1. Global Configuration
%% ================================================================

num_runs = 20;
Kfold = 5;

base_seed = 2026;
run_seeds = base_seed + (0:num_runs-1);

% AH-CWEC configuration
opts = struct();

opts.inner_folds = 3;
opts.reliability_folds = 3;

opts.mi_bins = 10;
opts.max_eval_samples = 250;

opts.num_coarse_steps = 12;
opts.fine_radius = 2;

opts.epsilon = 1e-6;
opts.threshold_floor = 1e-5;

opts.inner_seed = [];
opts.reliability_seed = [];

%% ================================================================
% 2. Runtime Safeguard
%% ================================================================

max_projected_method_runtime_s = 1800;

min_folds_before_runtime_check = 2;

%% ================================================================
% 3. Dataset Configuration
%
% Columns:
%   Dataset name
%   Dataset file
%   Number of classes
%   Preselected cluster number
%
% Preselected configurations are obtained from Experiment 2.
% They are used only for descriptive comparison.
%% ================================================================

datasets = {
    'Iris',             'iris.xlsx',             3,  1;
    'Seeds',            'seeds.xlsx',            3,  4;
    'Wine',             'wine.xlsx',             3, 12;
    'Balance',          'balance.xlsx',          3,  3;
    'Diabetes',         'diabetes.xlsx',         2,  4;
    'Haberman',         'haberman.xlsx',         2,  1;
    'Liver-disorders',  'liver-disorders.xlsx',  2,  3;
    'Planning',         'planning.xlsx',        2,  5;
    'Sonar',            'sonar.xlsx',            2, 57;
    'Soybean',          'soybean.xlsx',          4,  1
};

num_datasets = size(datasets, 1);

%% ================================================================
% 4. Method Configuration
%% ================================================================

method_names = {
    'Full D-S'
    'LBBFSA'
    'BIM-AFA'
    'TBM-Based'
    'CDRC'
    'Yager-NIBF'
    'GlobalDiscount-Pearson'
    'GlobalDiscount-Spearman'
    'GlobalDiscount-PS'
    'GlobalDiscount-Kendall'
    'GlobalDiscount-MI'
    'Weighted-NoCluster'
    'Cluster-NoWeighted'
    'AH-CWEC-Preselected'
    'AH-CWEC-Adaptive'
    'PCA-Evidence'
};

num_methods = numel(method_names);

ID_FULL_DS = 1;
ID_WEIGHTED = 12;
ID_UNWEIGHTED = 13;
ID_PRESELECTED = 14;
ID_ADAPTIVE = 15;
ID_PCA = 16;

% Preselected is excluded from formal rankings.
formal_method_ids = setdiff(1:num_methods, ID_PRESELECTED);

%% ================================================================
% 5. Complexity Limits
%% ================================================================

method_max_features = inf(num_methods, 1);

% BIM-AFA proactive feature-dimensionality restriction
method_max_features(3) = 20;

allow_dynamic_skip = true(num_methods, 1);

% Protect Full D-S and internal AH-CWEC variants.
allow_dynamic_skip([1, 12, 13, 14, 15]) = false;

%% ================================================================
% 6. Paths and Dependencies
%% ================================================================

script_full_path = mfilename('fullpath');

if isempty(script_full_path)
    code_dir = pwd;
else
    code_dir = fileparts(script_full_path);
end

parent_dir = fileparts(code_dir);
data_dir = code_dir;

output_file = fullfile( ...
    parent_dir, ...
    'Experiment3_Comparison_Final_PCA.xlsx');

raw_mat_file = fullfile( ...
    parent_dir, ...
    'Experiment3_Comparison_Final_PCA.mat');

required_functions = {
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required_functions)

    if exist(required_functions{i}, 'file') == 0

        error('Missing required dependency: %s', ...
            required_functions{i});

    end

end

%% ================================================================
% 7. Global Result Containers
%% ================================================================

dataset_mean_acc = nan(num_datasets, num_methods);
dataset_std_acc = nan(num_datasets, num_methods);

dataset_mean_brier = nan(num_datasets, num_methods);
dataset_std_brier = nan(num_datasets, num_methods);

dataset_mean_ba = nan(num_datasets, num_methods);
dataset_std_ba = nan(num_datasets, num_methods);

dataset_mean_f1 = nan(num_datasets, num_methods);
dataset_std_f1 = nan(num_datasets, num_methods);

dataset_mean_time = nan(num_datasets, num_methods);
dataset_std_time = nan(num_datasets, num_methods);

dataset_rank = nan(num_datasets, num_methods);

dataset_method_status = repmat( ...
    "Pending", num_datasets, num_methods);

dataset_method_reason = strings( ...
    num_datasets, num_methods);

dataset_num_samples = zeros(num_datasets, 1);
dataset_num_features = zeros(num_datasets, 1);

dataset_mean_clusters = nan(num_datasets, 1);
dataset_std_clusters = nan(num_datasets, 1);

dataset_mean_compression = nan(num_datasets, 1);

dataset_mean_candidates = nan(num_datasets, 1);

dataset_mean_selection_time = nan(num_datasets, 1);
dataset_mean_refit_time = nan(num_datasets, 1);

all_run_accuracy = cell(num_datasets, 1);
all_run_brier = cell(num_datasets, 1);
all_run_ba = cell(num_datasets, 1);
all_run_f1 = cell(num_datasets, 1);
all_run_time = cell(num_datasets, 1);

all_fold_accuracy = cell(num_datasets, 1);
all_fold_brier = cell(num_datasets, 1);
all_fold_time = cell(num_datasets, 1);

all_fold_assignment = cell(num_datasets, 1);

all_selected_clusters = cell(num_datasets, 1);
all_candidate_counts = cell(num_datasets, 1);
all_inner_validation_accuracy = cell(num_datasets, 1);

all_selection_time = cell(num_datasets, 1);
all_refit_time = cell(num_datasets, 1);

all_validation_audit = cell(num_datasets, 1);

%% ================================================================
% 8. Experiment Information
%% ================================================================

fprintf('\n');
fprintf('====================================================\n');
fprintf('Experiment 3: Comparative Study\n');
fprintf('====================================================\n');

fprintf('Datasets              : %d\n', num_datasets);
fprintf('Methods               : %d\n', num_methods);
fprintf('Repeated CV           : %d-fold x %d runs\n', ...
    Kfold, num_runs);

fprintf('Seeds                 : %d-%d\n', ...
    run_seeds(1), run_seeds(end));

fprintf('Reliability           : OOF Balanced Accuracy\n');
fprintf('Discriminability      : Mutual Information\n');
fprintf('MI bins               : %d\n', opts.mi_bins);
fprintf('Reliability folds     : %d\n', opts.reliability_folds);
fprintf('Selection folds       : %d\n', opts.inner_folds);
fprintf('Evaluation cap        : %d\n', opts.max_eval_samples);
fprintf('Coarse grid size      : %d\n', opts.num_coarse_steps);
fprintf('Fine radius           : %d\n', opts.fine_radius);

fprintf('Runtime budget        : %.1f s\n', ...
    max_projected_method_runtime_s);

fprintf('====================================================\n');

%% ================================================================
% 9. Dataset Loop
%% ================================================================

for d = 1:num_datasets

    dataset_name = datasets{d, 1};
    file_name = datasets{d, 2};
    K = datasets{d, 3};
    c_preselected = datasets{d, 4};

    nF = 2^K - 1;

    data_file = fullfile(data_dir, file_name);

    fprintf('\n\n');
    fprintf('####################################################\n');
    fprintf('Dataset %d/%d: %s\n', ...
        d, num_datasets, dataset_name);

    fprintf('####################################################\n');

    if ~isfile(data_file)
        error('Dataset file not found: %s', data_file);
    end

    %% ------------------------------------------------------------
    % 9.1 Read Dataset
    %% ------------------------------------------------------------

    T = readtable(data_file);

    [n_rows, n_cols] = size(T);

    num_features = n_cols - 1;

    dataset_num_samples(d) = n_rows;
    dataset_num_features(d) = num_features;

    if c_preselected > num_features

        error(['Dataset %s: preselected c=%d exceeds ' ...
            'feature dimension %d.'], ...
            dataset_name, c_preselected, num_features);

    end

    X = zeros(n_rows, num_features);

    for f = 1:num_features

        col = T{:, f};

        if isnumeric(col)

            X(:, f) = double(col);

        else

            X(:, f) = str2double(string(col));

        end

    end

    if any(~isfinite(X(:)))

        error('Dataset %s contains invalid feature values.', ...
            dataset_name);

    end

    y_raw = T{:, n_cols};

    y_cat = categorical(y_raw);

    if any(isundefined(y_cat))
        error('Dataset contains missing class labels.');
    end

    classes = categories(y_cat);

    if numel(classes) ~= K

        error('Dataset %s: expected K=%d, detected K=%d.', ...
            dataset_name, K, numel(classes));

    end

    y = zeros(n_rows, 1);

    for k = 1:K
        y(y_cat == classes{k}) = k;
    end

    fprintf('Samples      : %d\n', n_rows);
    fprintf('Features     : %d\n', num_features);
    fprintf('Classes      : %d\n', K);
    fprintf('Preselected c: %d\n', c_preselected);

    %% ------------------------------------------------------------
    % 9.2 Method Availability
    %% ------------------------------------------------------------

    method_active = true(num_methods, 1);

    for m = 1:num_methods

        if num_features > method_max_features(m)

            method_active(m) = false;

            dataset_method_status(d, m) = "Skipped";

            dataset_method_reason(d, m) = sprintf( ...
                'Feature dimension %d exceeds limit %g.', ...
                num_features, method_max_features(m));

            fprintf('[SKIP] %s: %s\n', ...
                method_names{m}, ...
                dataset_method_reason(d, m));

        end

    end

    %% ------------------------------------------------------------
    % 9.3 Fold-Level Containers
    %% ------------------------------------------------------------

    ACC = nan(num_runs, Kfold, num_methods);
    BRIER = nan(num_runs, Kfold, num_methods);

    TIME = nan(num_runs, Kfold, num_methods);

    RUN_BA = nan(num_runs, num_methods);
    RUN_F1 = nan(num_runs, num_methods);

    SELECTED_C = nan(num_runs, Kfold);
    CANDIDATE_COUNT = nan(num_runs, Kfold);
    INNER_ACC = nan(num_runs, Kfold);

    SELECTION_TIME = nan(num_runs, Kfold);
    REFIT_TIME = nan(num_runs, Kfold);

    VALIDATION_AUDIT = false(num_runs, Kfold);

    fold_assignment = zeros( ...
        n_rows, num_runs, 'uint16');

    %% ============================================================
    % 10. Repeated Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        rng(run_seeds(run), 'twister');

        cv = cvpartition(y, 'KFold', Kfold);

        fprintf('\n[%s] Run %d/%d | Seed=%d\n', ...
            dataset_name, run, num_runs, run_seeds(run));

        run_predictions = nan(n_rows, num_methods);

        for fold = 1:Kfold

            fold_assignment(test(cv, fold), run) = fold;

        end

        %% --------------------------------------------------------
        % Outer Fold
        %% --------------------------------------------------------

        for fold = 1:Kfold

            fprintf('  Fold %d/%d\n', fold, Kfold);

            train_idx = training(cv, fold);
            test_idx = test(cv, fold);

            assert(~any(train_idx & test_idx), ...
                'Outer training/test overlap.');

            X_train = X(train_idx, :);
            y_train = y(train_idx);

            X_test = X(test_idx, :);
            y_test = y(test_idx);

            n_test = size(X_test, 1);

            %% ----------------------------------------------------
            % A. Fold-Specific Random Seeds
            %% ----------------------------------------------------

            fold_opts = opts;

            fold_opts.inner_seed = ...
                base_seed + 10000 + ...
                (run-1)*Kfold + fold;

            fold_opts.reliability_seed = ...
                fold_opts.inner_seed + 50000;

            %% ----------------------------------------------------
            % B. Outer Gaussian Estimation
            %% ----------------------------------------------------

            [means, stds] = local_gaussian( ...
                X_train, y_train, K);

            %% ----------------------------------------------------
            % C. Generate Common Test BPAs
            %
            % Used by all methods operating on the original
            % feature-induced BPA representation.
            %% ----------------------------------------------------

            CBPA_all_test = local_make_bpas( ...
                X_test, means, stds, K);

            %% ----------------------------------------------------
            % D. Train Models
            %% ----------------------------------------------------

            models = cell(num_methods, 1);
            train_time = zeros(num_methods, 1);

            dummy_BPA = zeros(num_features, nF);
            dummy_BPA(:, end) = 1;

            % Train the adaptive model first because the
            % internal variants reuse its fitted structure.

            train_order = [15, 1:12, 13, 14, 16];

            for m = train_order

                if ~method_active(m)
                    continue;
                end

                try

                    t0 = tic;

                    switch m

                        %% ----------------------------------------
                        % Weighted-NoCluster
                        %% ----------------------------------------

                        case ID_WEIGHTED

                            model = local_weight_model( ...
                                X_train, ...
                                y_train, ...
                                K, ...
                                fold_opts.reliability_seed, ...
                                fold_opts);

                            w = model.base_w(:);

                            model.W = (w / sum(w)).';

                            model.c = 1;

                            % Ensure consistent weighting.

                            assert(isequal( ...
                                model.base_w, ...
                                models{ID_ADAPTIVE}.base_w), ...
                                'Inconsistent W4 feature weights.');

                            models{m} = model;

                        %% ----------------------------------------
                        % Cluster-NoWeighted
                        %% ----------------------------------------

                        case ID_UNWEIGHTED

                            model = models{ID_ADAPTIVE};

                            model.base_w = ...
                                ones(num_features, 1);

                            model = local_partition( ...
                                model, ...
                                models{ID_ADAPTIVE}.c);

                            assert(isequal( ...
                                model.cluster_id, ...
                                models{ID_ADAPTIVE}.cluster_id), ...
                                'Cluster partition mismatch.');

                            models{m} = model;

                        %% ----------------------------------------
                        % AH-CWEC-Preselected
                        %% ----------------------------------------

                        case ID_PRESELECTED

                            model = models{ID_ADAPTIVE};

                            model = local_partition( ...
                                model, c_preselected);

                            models{m} = model;

                        %% ----------------------------------------
                        % AH-CWEC-Adaptive
                        %% ----------------------------------------

                        case ID_ADAPTIVE

                            model = local_nested_fit( ...
                                X_train, ...
                                y_train, ...
                                K, ...
                                fold_opts);

                            models{m} = model;

                            SELECTED_C(run, fold) = ...
                                model.c;

                            CANDIDATE_COUNT(run, fold) = ...
                                model.candidate_count;

                            INNER_ACC(run, fold) = ...
                                model.best_accuracy;

                            SELECTION_TIME(run, fold) = ...
                                model.selection_time;

                            REFIT_TIME(run, fold) = ...
                                model.refit_time;

                            VALIDATION_AUDIT(run, fold) = ...
                                model.validation_passed;

                        %% ----------------------------------------
                        % External Comparison Methods
                        %% ----------------------------------------

                        otherwise

                            models{m} = train_method( ...
                                m, ...
                                X_train, ...
                                y_train, ...
                                dummy_BPA);

                    end

                    train_time(m) = toc(t0);

                    % Account for reused model estimation costs.

                    if m == ID_UNWEIGHTED

                        train_time(m) = ...
                            train_time(m) + ...
                            train_time(ID_ADAPTIVE);

                    elseif m == ID_PRESELECTED

                        train_time(m) = ...
                            train_time(m) + ...
                            models{ID_ADAPTIVE}.refit_time;

                    end

                catch ME

                    if ismember(m, [1, 12, 13, 14, 15])
                        rethrow(ME);
                    end

                    method_active(m) = false;

                    dataset_method_status(d, m) = "Skipped";

                    dataset_method_reason(d, m) = ...
                        "Training failed: " + string(ME.message);

                    ACC(:, :, m) = NaN;
                    BRIER(:, :, m) = NaN;
                    TIME(:, :, m) = NaN;

                    RUN_BA(:, m) = NaN;
                    RUN_F1(:, m) = NaN;

                    fprintf('[SKIP] %s: %s\n', ...
                        method_names{m}, ME.message);

                end

            end

            %% ----------------------------------------------------
            % E. Evaluate Models
            %% ----------------------------------------------------

            for m = 1:num_methods

                if ~method_active(m)
                    continue;
                end

                try

                    t0 = tic;

                    [predictions, probabilities] = ...
                        evaluate_method( ...
                            m, ...
                            models{m}, ...
                            X_train, ...
                            y_train, ...
                            X_test, ...
                            CBPA_all_test, ...
                            K);

                    test_time = toc(t0);

                    predictions = predictions(:);

                    assert(numel(predictions) == n_test, ...
                        'Prediction size mismatch.');

                    assert(all(ismember(predictions, 1:K)), ...
                        'Invalid predicted class.');

                    ACC(run, fold, m) = ...
                        mean(predictions == y_test);

                    run_predictions(test_idx, m) = ...
                        predictions;

                    if ~isempty(probabilities)

                        assert(isequal( ...
                            size(probabilities), ...
                            [n_test, K]), ...
                            'Probability size mismatch.');

                        BRIER(run, fold, m) = ...
                            compute_brier( ...
                                probabilities, y_test, K);

                    end

                    TIME(run, fold, m) = ...
                        train_time(m) + test_time;

                catch ME

                    if ismember(m, [1, 12, 13, 14, 15])
                        rethrow(ME);
                    end

                    method_active(m) = false;

                    dataset_method_status(d, m) = "Skipped";

                    dataset_method_reason(d, m) = ...
                        "Testing failed: " + string(ME.message);

                    ACC(:, :, m) = NaN;
                    BRIER(:, :, m) = NaN;
                    TIME(:, :, m) = NaN;

                    RUN_BA(:, m) = NaN;
                    RUN_F1(:, m) = NaN;

                    fprintf('[SKIP] %s: %s\n', ...
                        method_names{m}, ME.message);

                end

            end

            %% ----------------------------------------------------
            % F. Dynamic Runtime Safeguard
            %% ----------------------------------------------------

            total_expected_folds = num_runs * Kfold;

            for m = 1:num_methods

                if ~method_active(m) || ...
                        ~allow_dynamic_skip(m)

                    continue;

                end

                current_times = TIME(:, :, m);

                valid_times = current_times( ...
                    isfinite(current_times));

                completed_folds = numel(valid_times);

                if completed_folds < ...
                        min_folds_before_runtime_check

                    continue;

                end

                if completed_folds >= total_expected_folds
                    continue;
                end

                mean_fold_time = mean(valid_times);

                projected_total_time = ...
                    mean_fold_time * total_expected_folds;

                if projected_total_time > ...
                        max_projected_method_runtime_s

                    method_active(m) = false;

                    dataset_method_status(d, m) = "Skipped";

                    dataset_method_reason(d, m) = sprintf( ...
                        ['Projected runtime %.2f s exceeds ' ...
                         'budget %.2f s. Partial results discarded.'], ...
                        projected_total_time, ...
                        max_projected_method_runtime_s);

                    ACC(:, :, m) = NaN;
                    BRIER(:, :, m) = NaN;
                    TIME(:, :, m) = NaN;

                    RUN_BA(:, m) = NaN;
                    RUN_F1(:, m) = NaN;

                    fprintf('[RUNTIME SKIP] %s\n', ...
                        method_names{m});

                end

            end

            fprintf(['    AH-CWEC: c=%d/%d | ' ...
                'Inner Acc=%.2f%% | Candidates=%d | ' ...
                'Test Acc=%.2f%%\n'], ...
                SELECTED_C(run, fold), ...
                num_features, ...
                100*INNER_ACC(run, fold), ...
                CANDIDATE_COUNT(run, fold), ...
                100*ACC(run, fold, ID_ADAPTIVE));

        end

        %% --------------------------------------------------------
        % Run-Level Balanced Accuracy and Macro-F1
        %
        % Computed from pooled out-of-fold test predictions.
        %% --------------------------------------------------------

        for m = 1:num_methods

            if ~method_active(m)
                continue;
            end

            if all(isfinite(run_predictions(:, m)))

                [RUN_BA(run, m), RUN_F1(run, m)] = ...
                    classification_metrics( ...
                        y, run_predictions(:, m), K);

            end

        end

    end

    %% ============================================================
    % 11. Completion Status
    %% ============================================================

    for m = 1:num_methods

        if dataset_method_status(d, m) == "Skipped"
            continue;
        end

        current_acc = ACC(:, :, m);

        if all(isfinite(current_acc(:)))

            dataset_method_status(d, m) = "Completed";

        else

            dataset_method_status(d, m) = "Skipped";

            dataset_method_reason(d, m) = ...
                "Incomplete fold results.";

            ACC(:, :, m) = NaN;
            BRIER(:, :, m) = NaN;
            TIME(:, :, m) = NaN;

            RUN_BA(:, m) = NaN;
            RUN_F1(:, m) = NaN;

        end

    end

    %% ============================================================
    % 12. Run-Level CV Results
    %% ============================================================

    run_accuracy = reshape( ...
        mean(ACC, 2), num_runs, num_methods);

    run_brier = reshape( ...
        mean(BRIER, 2), num_runs, num_methods);

    run_time = reshape( ...
        mean(TIME, 2), num_runs, num_methods);

    %% ============================================================
    % 13. Dataset-Level Statistics
    %% ============================================================

    for m = 1:num_methods

        if dataset_method_status(d, m) ~= "Completed"
            continue;
        end

        dataset_mean_acc(d, m) = ...
            100 * mean(run_accuracy(:, m));

        dataset_std_acc(d, m) = ...
            100 * std(run_accuracy(:, m), 0);

        dataset_mean_ba(d, m) = ...
            100 * mean(RUN_BA(:, m));

        dataset_std_ba(d, m) = ...
            100 * std(RUN_BA(:, m), 0);

        dataset_mean_f1(d, m) = ...
            100 * mean(RUN_F1(:, m));

        dataset_std_f1(d, m) = ...
            100 * std(RUN_F1(:, m), 0);

        if all(isfinite(run_brier(:, m)))

            dataset_mean_brier(d, m) = ...
                mean(run_brier(:, m));

            dataset_std_brier(d, m) = ...
                std(run_brier(:, m), 0);

        end

        dataset_mean_time(d, m) = ...
            mean(run_time(:, m));

        dataset_std_time(d, m) = ...
            std(run_time(:, m), 0);

    end

    %% ------------------------------------------------------------
    % AH-CWEC Compression Statistics
    %% ------------------------------------------------------------

    dataset_mean_clusters(d) = mean(SELECTED_C(:));

    dataset_std_clusters(d) = std(SELECTED_C(:), 0);

    dataset_mean_compression(d) = ...
        100 * (1 - mean(SELECTED_C(:))/num_features);

    dataset_mean_candidates(d) = ...
        mean(CANDIDATE_COUNT(:));

    dataset_mean_selection_time(d) = ...
        mean(SELECTION_TIME(:));

    dataset_mean_refit_time(d) = ...
        mean(REFIT_TIME(:));

    %% ------------------------------------------------------------
    % Available-Method Ranking
    % Exclude the descriptive Preselected configuration.
    %% ------------------------------------------------------------

    rank_values = dataset_mean_acc(d, :);

    rank_values(ID_PRESELECTED) = NaN;

    dataset_rank(d, :) = rank_with_missing(rank_values);

    %% ============================================================
    % 14. Store Raw Results
    %% ============================================================

    all_run_accuracy{d} = run_accuracy;
    all_run_brier{d} = run_brier;
    all_run_ba{d} = RUN_BA;
    all_run_f1{d} = RUN_F1;
    all_run_time{d} = run_time;

    all_fold_accuracy{d} = ACC;
    all_fold_brier{d} = BRIER;
    all_fold_time{d} = TIME;

    all_fold_assignment{d} = fold_assignment;

    all_selected_clusters{d} = SELECTED_C;
    all_candidate_counts{d} = CANDIDATE_COUNT;
    all_inner_validation_accuracy{d} = INNER_ACC;

    all_selection_time{d} = SELECTION_TIME;
    all_refit_time{d} = REFIT_TIME;

    all_validation_audit{d} = VALIDATION_AUDIT;

    assert(all(VALIDATION_AUDIT(:)), ...
        'Nested validation audit failed.');

    %% ============================================================
    % 15. Console Results
    %% ============================================================

    fprintf('\n');
    fprintf('====================================================\n');
    fprintf('%s: Comparative Results\n', dataset_name);
    fprintf('====================================================\n');

    for m = 1:num_methods

        if dataset_method_status(d, m) == "Completed"

            fprintf(['%-26s | Acc=%6.2f +/- %5.2f%% | ' ...
                'BA=%6.2f | F1=%6.2f | ' ...
                'Brier=%.5f | Time=%.4fs\n'], ...
                method_names{m}, ...
                dataset_mean_acc(d, m), ...
                dataset_std_acc(d, m), ...
                dataset_mean_ba(d, m), ...
                dataset_mean_f1(d, m), ...
                dataset_mean_brier(d, m), ...
                dataset_mean_time(d, m));

        else

            fprintf('%-26s | SKIPPED | %s\n', ...
                method_names{m}, ...
                dataset_method_reason(d, m));

        end

    end

    fprintf('\nAH-CWEC compression statistics:\n');

    fprintf('Mean selected clusters : %.3f\n', ...
        dataset_mean_clusters(d));

    fprintf('Compression ratio      : %.2f%%\n', ...
        dataset_mean_compression(d));

    fprintf('Mean evaluated configs : %.3f\n', ...
        dataset_mean_candidates(d));

    fprintf('Mean selection time    : %.5f s\n', ...
        dataset_mean_selection_time(d));

    fprintf('Mean refit time        : %.5f s\n', ...
        dataset_mean_refit_time(d));

end

%% ================================================================
% 16. Overall Statistics
%% ================================================================

average_rank = mean(dataset_rank, 1, 'omitnan');

datasets_completed = sum( ...
    isfinite(dataset_mean_acc), 1);

overall_mean_acc = mean( ...
    dataset_mean_acc, 1, 'omitnan');

overall_mean_ba = mean( ...
    dataset_mean_ba, 1, 'omitnan');

overall_mean_f1 = mean( ...
    dataset_mean_f1, 1, 'omitnan');

overall_mean_brier = mean( ...
    dataset_mean_brier, 1, 'omitnan');

overall_mean_time = mean( ...
    dataset_mean_time, 1, 'omitnan');

%% ================================================================
% 17. Common-Method Ranking
%
% Only methods completed on all datasets are included.
% AH-CWEC-Preselected is excluded.
%% ================================================================

common_method_ids = formal_method_ids( ...
    all(isfinite(dataset_mean_acc(:, formal_method_ids)), 1));

common_rank = nan(num_datasets, num_methods);

for d = 1:num_datasets

    common_rank(d, common_method_ids) = ...
        tiedrank(-dataset_mean_acc(d, common_method_ids));

end

common_average_rank = mean(common_rank, 1, 'omitnan');

%% ================================================================
% 18. Statistical Analysis
%% ================================================================

% Friedman test across common methods.

if numel(common_method_ids) >= 3

    [friedman_p_acc, friedman_table_acc] = ...
        friedman( ...
            dataset_mean_acc(:, common_method_ids), ...
            1, 'off');

else

    friedman_p_acc = NaN;
    friedman_table_acc = {};

end

% Common methods with complete Brier results.

common_brier_ids = formal_method_ids( ...
    all(isfinite(dataset_mean_brier(:, formal_method_ids)), 1));

if numel(common_brier_ids) >= 3

    [friedman_p_brier, friedman_table_brier] = ...
        friedman( ...
            dataset_mean_brier(:, common_brier_ids), ...
            1, 'off');

else

    friedman_p_brier = NaN;
    friedman_table_brier = {};

end

%% ---------------------------------------------------------------
% Pairwise Wilcoxon Signed-Rank Tests
% AH-CWEC-Adaptive versus each formal comparison method
%% ---------------------------------------------------------------

comparison_ids = setdiff( ...
    formal_method_ids, ID_ADAPTIVE);

num_comparisons = numel(comparison_ids);

p_acc = nan(num_comparisons, 1);
p_brier = nan(num_comparisons, 1);

acc_gain = nan(num_comparisons, 1);
brier_reduction = nan(num_comparisons, 1);

paired_datasets_acc = zeros(num_comparisons, 1);
paired_datasets_brier = zeros(num_comparisons, 1);

wins_acc = zeros(num_comparisons, 1);
ties_acc = zeros(num_comparisons, 1);
losses_acc = zeros(num_comparisons, 1);

for i = 1:num_comparisons

    m = comparison_ids(i);

    %% Accuracy

    a = dataset_mean_acc(:, ID_ADAPTIVE);
    b = dataset_mean_acc(:, m);

    valid = isfinite(a) & isfinite(b);

    paired_datasets_acc(i) = nnz(valid);

    if any(valid)

        delta = a(valid) - b(valid);

        acc_gain(i) = mean(delta);

        wins_acc(i) = nnz(delta > 1e-10);
        ties_acc(i) = nnz(abs(delta) <= 1e-10);
        losses_acc(i) = nnz(delta < -1e-10);

        p_acc(i) = paired_signedrank(delta);

    end

    %% Brier Score

    a = dataset_mean_brier(:, ID_ADAPTIVE);
    b = dataset_mean_brier(:, m);

    valid = isfinite(a) & isfinite(b);

    paired_datasets_brier(i) = nnz(valid);

    if any(valid)

        delta = b(valid) - a(valid);

        brier_reduction(i) = mean(delta);

        p_brier(i) = paired_signedrank(delta);

    end

end

p_acc_holm = holm_adjust(p_acc);
p_brier_holm = holm_adjust(p_brier);

PairwiseTable = table( ...
    string(method_names(comparison_ids)), ...
    paired_datasets_acc, ...
    acc_gain, ...
    wins_acc, ...
    ties_acc, ...
    losses_acc, ...
    p_acc, ...
    p_acc_holm, ...
    paired_datasets_brier, ...
    brier_reduction, ...
    p_brier, ...
    p_brier_holm, ...
    'VariableNames', { ...
    'Comparison_Method', ...
    'Paired_Datasets_Accuracy', ...
    'Accuracy_Gain_PercentagePoints', ...
    'Wins', ...
    'Ties', ...
    'Losses', ...
    'Accuracy_p', ...
    'Accuracy_Holm_p', ...
    'Paired_Datasets_Brier', ...
    'Brier_Reduction', ...
    'Brier_p', ...
    'Brier_Holm_p'});

FriedmanTable = table( ...
    ["Accuracy"; "Brier"], ...
    [numel(common_method_ids); numel(common_brier_ids)], ...
    [friedman_p_acc; friedman_p_brier], ...
    'VariableNames', { ...
    'Metric', 'Number_of_Methods', 'Friedman_p'});

%% ================================================================
% 19. Construct Excel Tables
%% ================================================================

dataset_variable_names = matlab.lang.makeValidName( ...
    datasets(:, 1));

%% Main Accuracy Table

result_string = strings(num_methods, num_datasets);

for m = 1:num_methods

    for d = 1:num_datasets

        if isfinite(dataset_mean_acc(d, m))

            result_string(m, d) = sprintf( ...
                '%.2f +/- %.2f', ...
                dataset_mean_acc(d, m), ...
                dataset_std_acc(d, m));

        else

            result_string(m, d) = "N/A";

        end

    end

end

AccuracyTable = array2table( ...
    result_string, ...
    'VariableNames', dataset_variable_names);

AccuracyTable = addvars( ...
    AccuracyTable, ...
    string(method_names), ...
    'Before', 1, ...
    'NewVariableNames', 'Method');

AccuracyTable.Common_Average_Rank = ...
    common_average_rank(:);

AccuracyTable.Available_Average_Rank = ...
    average_rank(:);

AccuracyTable.Datasets_Completed = ...
    datasets_completed(:);

%% Numeric Metric Tables

MeanAccuracyTable = make_metric_table( ...
    dataset_mean_acc, method_names, dataset_variable_names);

StdAccuracyTable = make_metric_table( ...
    dataset_std_acc, method_names, dataset_variable_names);

MeanBATable = make_metric_table( ...
    dataset_mean_ba, method_names, dataset_variable_names);

StdBATable = make_metric_table( ...
    dataset_std_ba, method_names, dataset_variable_names);

MeanF1Table = make_metric_table( ...
    dataset_mean_f1, method_names, dataset_variable_names);

StdF1Table = make_metric_table( ...
    dataset_std_f1, method_names, dataset_variable_names);

MeanBrierTable = make_metric_table( ...
    dataset_mean_brier, method_names, dataset_variable_names);

StdBrierTable = make_metric_table( ...
    dataset_std_brier, method_names, dataset_variable_names);

RankTable = make_metric_table( ...
    dataset_rank, method_names, dataset_variable_names);

RankTable.Average_Rank = average_rank(:);

CommonRankTable = make_metric_table( ...
    common_rank, method_names, dataset_variable_names);

CommonRankTable.Average_Rank = common_average_rank(:);

RuntimeTable = make_metric_table( ...
    dataset_mean_time, method_names, dataset_variable_names);

RuntimeTable.Overall_Mean_Runtime_s = overall_mean_time(:);

%% Overall Summary

OverallTable = table( ...
    string(method_names), ...
    overall_mean_acc(:), ...
    overall_mean_ba(:), ...
    overall_mean_f1(:), ...
    overall_mean_brier(:), ...
    average_rank(:), ...
    common_average_rank(:), ...
    overall_mean_time(:), ...
    datasets_completed(:), ...
    'VariableNames', { ...
    'Method', ...
    'Mean_Accuracy', ...
    'Mean_Balanced_Accuracy', ...
    'Mean_Macro_F1', ...
    'Mean_Brier', ...
    'Available_Average_Rank', ...
    'Common_Average_Rank', ...
    'Mean_Runtime_s', ...
    'Datasets_Completed'});

%% AH-CWEC Compression Statistics

CompressionTable = table( ...
    string(datasets(:, 1)), ...
    dataset_num_features, ...
    dataset_mean_clusters, ...
    dataset_std_clusters, ...
    dataset_mean_compression, ...
    dataset_mean_candidates, ...
    dataset_mean_selection_time, ...
    dataset_mean_refit_time, ...
    'VariableNames', { ...
    'Dataset', ...
    'Original_Features', ...
    'Mean_Selected_Clusters', ...
    'Std_Selected_Clusters', ...
    'Compression_Percent', ...
    'Mean_Evaluated_Configurations', ...
    'Selection_Time_s', ...
    'Refit_Time_s'});

%% Dataset Configuration

DatasetConfigTable = table( ...
    string(datasets(:, 1)), ...
    string(datasets(:, 2)), ...
    cell2mat(datasets(:, 3)), ...
    cell2mat(datasets(:, 4)), ...
    dataset_num_samples, ...
    dataset_num_features, ...
    'VariableNames', { ...
    'Dataset', ...
    'File', ...
    'Classes', ...
    'Preselected_c', ...
    'Samples', ...
    'Features'});

%% Method Status

Status_Dataset = strings(num_datasets*num_methods, 1);
Status_Method = strings(num_datasets*num_methods, 1);
Status_State = strings(num_datasets*num_methods, 1);
Status_Reason = strings(num_datasets*num_methods, 1);

row = 0;

for d = 1:num_datasets

    for m = 1:num_methods

        row = row + 1;

        Status_Dataset(row) = string(datasets{d, 1});
        Status_Method(row) = string(method_names{m});

        Status_State(row) = dataset_method_status(d, m);
        Status_Reason(row) = dataset_method_reason(d, m);

    end

end

MethodStatusTable = table( ...
    Status_Dataset, ...
    Status_Method, ...
    Status_State, ...
    Status_Reason, ...
    'VariableNames', { ...
    'Dataset', 'Method', 'Status', 'Reason'});

%% Reproducibility

ReproducibilityTable = table( ...
    [ ...
    "Number of runs";
    "Outer folds";
    "First seed";
    "Last seed";
    "Weighting mechanism";
    "Reliability folds";
    "Selection folds";
    "MI bins";
    "Association";
    "Linkage";
    "Evaluation cap";
    "Coarse grid";
    "Fine radius";
    "Threshold floor";
    "Weight epsilon";
    "Preselected ranking";
    "Runtime budget";
    "BIM-AFA feature limit";
    "Runtime scope"
    ], ...
    [ ...
    string(num_runs);
    string(Kfold);
    string(run_seeds(1));
    string(run_seeds(end));
    "OOF Balanced Accuracy + MI";
    string(opts.reliability_folds);
    string(opts.inner_folds);
    string(opts.mi_bins);
    "Kendall";
    "Average";
    string(opts.max_eval_samples);
    string(opts.num_coarse_steps);
    string(opts.fine_radius);
    string(opts.threshold_floor);
    string(opts.epsilon);
    "Excluded";
    string(max_projected_method_runtime_s);
    string(method_max_features(3));
    "Method-specific training + testing"
    ], ...
    'VariableNames', {'Setting', 'Value'});

%% Validation Audit Table

AuditTable = table();

for d = 1:num_datasets

    [rr, ff] = ndgrid(1:num_runs, 1:Kfold);

    n = num_runs*Kfold;

    temp = table( ...
        repmat(string(datasets{d, 1}), n, 1), ...
        rr(:), ...
        ff(:), ...
        reshape(all_selected_clusters{d}, [], 1), ...
        reshape(all_candidate_counts{d}, [], 1), ...
        reshape(all_inner_validation_accuracy{d}, [], 1), ...
        reshape(all_validation_audit{d}, [], 1), ...
        'VariableNames', { ...
        'Dataset', ...
        'Run', ...
        'Fold', ...
        'Selected_c', ...
        'Evaluated_Configurations', ...
        'Inner_Validation_Accuracy', ...
        'Validation_Passed'});

    AuditTable = [AuditTable; temp];

end

%% ================================================================
% 20. Write Excel
%% ================================================================

if isfile(output_file)
    delete(output_file);
end

writetable(AccuracyTable, ...
    output_file, 'Sheet', 'Comparison Results');

writetable(OverallTable, ...
    output_file, 'Sheet', 'Overall Summary');

writetable(MeanAccuracyTable, ...
    output_file, 'Sheet', 'Mean Accuracy');

writetable(StdAccuracyTable, ...
    output_file, 'Sheet', 'Std Accuracy');

writetable(MeanBATable, ...
    output_file, 'Sheet', 'Balanced Accuracy');

writetable(StdBATable, ...
    output_file, 'Sheet', 'Std Balanced Accuracy');

writetable(MeanF1Table, ...
    output_file, 'Sheet', 'Macro F1');

writetable(StdF1Table, ...
    output_file, 'Sheet', 'Std Macro F1');

writetable(MeanBrierTable, ...
    output_file, 'Sheet', 'Mean Brier');

writetable(StdBrierTable, ...
    output_file, 'Sheet', 'Std Brier');

writetable(RankTable, ...
    output_file, 'Sheet', 'Available Ranks');

writetable(CommonRankTable, ...
    output_file, 'Sheet', 'Common Ranks');

writetable(RuntimeTable, ...
    output_file, 'Sheet', 'Runtime');

writetable(CompressionTable, ...
    output_file, 'Sheet', 'Compression');

writetable(FriedmanTable, ...
    output_file, 'Sheet', 'Friedman');

writetable(PairwiseTable, ...
    output_file, 'Sheet', 'Pairwise Tests');

writetable(MethodStatusTable, ...
    output_file, 'Sheet', 'Method Status');

writetable(DatasetConfigTable, ...
    output_file, 'Sheet', 'Dataset Config');

writetable(ReproducibilityTable, ...
    output_file, 'Sheet', 'Reproducibility');

writetable(AuditTable, ...
    output_file, 'Sheet', 'Validation Audit');

%% Dataset-Specific Results

for d = 1:num_datasets

    DatasetTable = table( ...
        string(method_names), ...
        dataset_mean_acc(d, :).', ...
        dataset_std_acc(d, :).', ...
        dataset_mean_ba(d, :).', ...
        dataset_std_ba(d, :).', ...
        dataset_mean_f1(d, :).', ...
        dataset_std_f1(d, :).', ...
        dataset_mean_brier(d, :).', ...
        dataset_std_brier(d, :).', ...
        dataset_rank(d, :).', ...
        common_rank(d, :).', ...
        dataset_mean_time(d, :).', ...
        dataset_std_time(d, :).', ...
        dataset_method_status(d, :).', ...
        dataset_method_reason(d, :).', ...
        'VariableNames', { ...
        'Method', ...
        'Mean_Accuracy', ...
        'Std_Accuracy', ...
        'Mean_Balanced_Accuracy', ...
        'Std_Balanced_Accuracy', ...
        'Mean_Macro_F1', ...
        'Std_Macro_F1', ...
        'Mean_Brier', ...
        'Std_Brier', ...
        'Available_Rank', ...
        'Common_Rank', ...
        'Mean_Runtime_s', ...
        'Std_Runtime_s', ...
        'Status', ...
        'Reason'});

    sheet_name = matlab.lang.makeValidName(datasets{d, 1});

    writetable(DatasetTable, ...
        output_file, 'Sheet', sheet_name);

end

%% ================================================================
% 21. Save Raw Results
%% ================================================================

save(raw_mat_file, ...
    'datasets', ...
    'method_names', ...
    'opts', ...
    'num_runs', ...
    'Kfold', ...
    'base_seed', ...
    'run_seeds', ...
    'dataset_mean_acc', ...
    'dataset_std_acc', ...
    'dataset_mean_ba', ...
    'dataset_std_ba', ...
    'dataset_mean_f1', ...
    'dataset_std_f1', ...
    'dataset_mean_brier', ...
    'dataset_std_brier', ...
    'dataset_mean_time', ...
    'dataset_std_time', ...
    'dataset_rank', ...
    'common_rank', ...
    'average_rank', ...
    'common_average_rank', ...
    'datasets_completed', ...
    'dataset_mean_clusters', ...
    'dataset_std_clusters', ...
    'dataset_mean_compression', ...
    'dataset_mean_candidates', ...
    'dataset_mean_selection_time', ...
    'dataset_mean_refit_time', ...
    'dataset_method_status', ...
    'dataset_method_reason', ...
    'dataset_num_samples', ...
    'dataset_num_features', ...
    'all_run_accuracy', ...
    'all_run_brier', ...
    'all_run_ba', ...
    'all_run_f1', ...
    'all_run_time', ...
    'all_fold_accuracy', ...
    'all_fold_brier', ...
    'all_fold_time', ...
    'all_fold_assignment', ...
    'all_selected_clusters', ...
    'all_candidate_counts', ...
    'all_inner_validation_accuracy', ...
    'all_selection_time', ...
    'all_refit_time', ...
    'all_validation_audit', ...
    'common_method_ids', ...
    'common_brier_ids', ...
    'friedman_p_acc', ...
    'friedman_p_brier', ...
    'friedman_table_acc', ...
    'friedman_table_brier', ...
    'PairwiseTable', ...
    'FriedmanTable', ...
    'AuditTable', ...
    'max_projected_method_runtime_s', ...
    'method_max_features');

%% ================================================================
% 22. Final Console Summary
%% ================================================================

fprintf('\n\n');
fprintf('====================================================\n');
fprintf('ALL DATASETS COMPLETED\n');
fprintf('====================================================\n');

disp(OverallTable);

fprintf('\nFriedman test:\n');

fprintf('Accuracy p-value : %.8g\n', friedman_p_acc);
fprintf('Brier p-value    : %.8g\n', friedman_p_brier);

fprintf('\nAH-CWEC-Adaptive overall results:\n');

fprintf('Mean Accuracy          : %.4f%%\n', ...
    overall_mean_acc(ID_ADAPTIVE));

fprintf('Mean Balanced Accuracy : %.4f%%\n', ...
    overall_mean_ba(ID_ADAPTIVE));

fprintf('Mean Macro-F1          : %.4f%%\n', ...
    overall_mean_f1(ID_ADAPTIVE));

fprintf('Mean Brier             : %.6f\n', ...
    overall_mean_brier(ID_ADAPTIVE));

fprintf('Common Average Rank    : %.4f\n', ...
    common_average_rank(ID_ADAPTIVE));

fprintf('Mean Compression       : %.4f%%\n', ...
    mean(dataset_mean_compression));

fprintf('\nExcel results:\n%s\n', output_file);
fprintf('\nMAT results:\n%s\n', raw_mat_file);

fprintf('====================================================\n');

%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================

%% ================================================================
% Function 1: Train External Comparison Methods
%% ================================================================

function model = train_method( ...
    method_id, X_train, y_train, dummy_BPA)

    switch method_id

        case 1

            % Full D-S
            model = [];

        case 2

            % LBBFSA
            model = LBBFSA( ...
                'train', X_train, y_train);

        case 3

            % BIM-AFA
            model = BIM_AFA( ...
                'train', X_train, y_train);

        case 4

            % TBM-Based
            model = [];

        case 5

            % CDRC
            model = [];

        case 6

            % Yager-NIBF
            R = corr( ...
                X_train, ...
                'Type', 'Pearson', ...
                'Rows', 'pairwise');

            R(~isfinite(R)) = 0;

            R(1:size(R, 1)+1:end) = 1;

            lambda_matrix = 1 - abs(R);

            lambda_matrix( ...
                1:size(lambda_matrix, 1)+1:end) = 0;

            model = struct( ...
                'lambda_matrix', lambda_matrix);

        case 7

            [~, alpha, ~] = GlobalDiscount_Pearson( ...
                X_train, dummy_BPA);

            model = struct('alpha', alpha);

        case 8

            [~, alpha, ~] = GlobalDiscount_Spearman( ...
                X_train, dummy_BPA);

            model = struct('alpha', alpha);

        case 9

            [~, alpha, ~] = ...
                GlobalDiscount_PearsonAndSpearman( ...
                    X_train, dummy_BPA);

            model = struct('alpha', alpha);

        case 10

            [~, alpha, ~] = GlobalDiscount_Kendall( ...
                X_train, dummy_BPA);

            model = struct('alpha', alpha);

        case 11

            [~, alpha, ~] = GlobalDiscount_MI( ...
                X_train, dummy_BPA);

            model = struct('alpha', alpha);

        case 16

            % PCA-Evidence
            model = PCA_Evidence( ...
                'train', X_train, y_train);

        otherwise

            error('Unsupported external method ID: %d', ...
                method_id);

    end

end

%% ================================================================
% Function 2: Evaluate Comparison Methods
%% ================================================================

function [predictions, probabilities] = evaluate_method( ...
    method_id, model, X_train, y_train, ...
    X_test, CBPA_all_test, K)

    n_test = size(X_test, 1);

    predictions = zeros(n_test, 1);

    probabilities = zeros(n_test, K);

    %% BIM-AFA Independent Classification Space

    if method_id == 3

        Xtr_bim = BIM_AFA( ...
            'apply', X_train, model);

        Xte_bim = BIM_AFA( ...
            'apply', X_test, model);

        svm_bim = fitcecoc(Xtr_bim, y_train);

        predictions = predict(svm_bim, Xte_bim);

        % Raw ECOC scores are not calibrated probabilities.
        probabilities = [];

        return;

    end

    %% BPA-Based Classification

    for j = 1:n_test

        CBPA = CBPA_all_test{j};

        switch method_id

            case 1

                m_final = fuse_bpas(CBPA, K);

            case 2

                selected_CBPA = LBBFSA( ...
                    'select', CBPA, model);

                if isempty(selected_CBPA)

                    probabilities(j, :) = ones(1, K)/K;

                    % Uniform prediction with fixed tie breaking.
                    predictions(j) = 1;

                    continue;

                end

                m_final = fuse_bpas(selected_CBPA, K);

            case 4

                comb_tbm = [0, CBPA(1, :)];

                for k_idx = 2:size(CBPA, 1)

                    comb_tbm = ...
                        Combination_DistinctEvidence_Smets( ...
                            comb_tbm, ...
                            [0, CBPA(k_idx, :)], ...
                            []);

                end

                m_final = normalize_bba_local( ...
                    comb_tbm(2:end));

            case 5

                [m_final, ~, ~] = CDRC(CBPA);

            case 6

                [m_final, ~, ~, ~] = ...
                    Aggregation_NonIndependent_BeliefStructures( ...
                        CBPA, model.lambda_matrix);

            case 7

                [m_final, ~, ~] = ...
                    GlobalDiscount_Pearson( ...
                        model.alpha, CBPA);

            case 8

                [m_final, ~, ~] = ...
                    GlobalDiscount_Spearman( ...
                        model.alpha, CBPA);

            case 9

                [m_final, ~, ~] = ...
                    GlobalDiscount_PearsonAndSpearman( ...
                        model.alpha, CBPA);

            case 10

                [m_final, ~, ~] = ...
                    GlobalDiscount_Kendall( ...
                        model.alpha, CBPA);

            case 11

                [m_final, ~, ~] = ...
                    GlobalDiscount_MI( ...
                        model.alpha, CBPA);

            case {12, 13, 14, 15}

                % Latest AH-CWEC and its variants.

                compressed_CBPA = model.W * CBPA;

                compressed_CBPA = ...
                    normalize_bpa_matrix(compressed_CBPA);

                m_final = fuse_bpas(compressed_CBPA, K);

            case 16

                % PCA-Evidence
                PCA_CBPA = PCA_Evidence( ...
                    'apply', ...
                    X_test(j, :), ...
                    [], ...
                    model);

                m_final = fuse_bpas(PCA_CBPA, K);

            otherwise

                error('Unsupported method ID: %d', ...
                    method_id);

        end

        m_final = normalize_bba_local(m_final);

        betP = bpa_to_ppt(m_final, K);

        probabilities(j, :) = betP;

        [~, predictions(j)] = max(betP);

    end

end

%% ================================================================
% Function 3: Latest AH-CWEC Nested-CV Model
%% ================================================================

function model = local_nested_fit(X, y, K, opts)

    total_timer = tic;
    selection_timer = tic;

    y = y(:);

    d = size(X, 2);

    old_rng = rng;

    rng_cleanup = onCleanup(@() rng(old_rng)); %#ok<NASGU>

    rng(opts.inner_seed, 'twister');

    class_counts = accumarray(y, 1, [K, 1]);

    assert(all(class_counts >= opts.inner_folds), ...
        'Insufficient samples for stratified inner CV.');

    cv_inner = cvpartition( ...
        y, 'KFold', opts.inner_folds);

    Ls = cv_inner.NumTestSets;

    inner_models = cell(Ls, 1);
    inner_BPA = cell(Ls, 1);
    inner_labels = cell(Ls, 1);

    inner_train_indices = cell(Ls, 1);
    inner_eval_indices = cell(Ls, 1);

    coarse_candidates = unique([1, d]);

    validation_passed = true;

    %% ------------------------------------------------------------
    % Stage 1: Inner-Fold Model Estimation
    %% ------------------------------------------------------------

    for l = 1:Ls

        train_idx = training(cv_inner, l);
        val_idx = find(test(cv_inner, l));

        assert(~any(train_idx(val_idx)), ...
            'Inner training/validation overlap.');

        X_inner_train = X(train_idx, :);
        y_inner_train = y(train_idx);

        %% Train independently inside the inner training subset.

        inner_models{l} = local_base_fit( ...
            X_inner_train, ...
            y_inner_train, ...
            K, ...
            opts.reliability_seed + l, ...
            opts);

        %% Stratified evaluation subset

        rng(opts.inner_seed + l, 'twister');

        eval_idx = stratified_cap( ...
            val_idx, ...
            y, ...
            K, ...
            opts.max_eval_samples);

        assert(~any(train_idx(eval_idx)), ...
            'Evaluation subset overlaps inner training data.');

        assert(all(ismember(eval_idx, val_idx)), ...
            'Evaluation samples outside inner validation fold.');

        inner_train_indices{l} = find(train_idx);
        inner_eval_indices{l} = eval_idx;

        inner_labels{l} = y(eval_idx);

        %% Generate validation BPAs using inner-trained parameters.

        inner_BPA{l} = local_make_bpas( ...
            X(eval_idx, :), ...
            inner_models{l}.means, ...
            inner_models{l}.stds, ...
            K);

        %% Coarse candidate generation

        Z = inner_models{l}.Z;

        if d > 1

            Dmax = max(Z(:, 3));

            thresholds = max( ...
                linspace(0, Dmax, opts.num_coarse_steps), ...
                opts.threshold_floor);

            for t = 1:numel(thresholds)

                c_candidate = ...
                    d - sum(Z(:, 3) <= thresholds(t));

                coarse_candidates = union( ...
                    coarse_candidates, ...
                    c_candidate);

            end

        end

    end

    coarse_candidates = sort(unique(coarse_candidates));

    %% ------------------------------------------------------------
    % Stage 2: Coarse Search
    %% ------------------------------------------------------------

    scores = nan(1, d);

    for c = coarse_candidates

        scores(c) = local_candidate_score( ...
            c, ...
            inner_models, ...
            inner_BPA, ...
            inner_labels, ...
            K);

    end

    coarse_best = max(scores(coarse_candidates));

    coarse_ties = coarse_candidates( ...
        scores(coarse_candidates) >= coarse_best - 1e-12);

    c_coarse = min(coarse_ties);

    %% ------------------------------------------------------------
    % Stage 3: Fine Search
    %% ------------------------------------------------------------

    offsets = -opts.fine_radius:opts.fine_radius;

    offsets(offsets == 0) = [];

    fine_candidates = intersect( ...
        1:d, c_coarse + offsets);

    fine_candidates = setdiff( ...
        fine_candidates, coarse_candidates);

    for c = fine_candidates

        scores(c) = local_candidate_score( ...
            c, ...
            inner_models, ...
            inner_BPA, ...
            inner_labels, ...
            K);

    end

    evaluated_candidates = find(isfinite(scores));

    best_accuracy = max(scores(evaluated_candidates));

    best_candidates = evaluated_candidates( ...
        scores(evaluated_candidates) >= ...
        best_accuracy - 1e-12);

    % Prefer stronger compression when scores are tied.
    c_star = min(best_candidates);

    selection_time = toc(selection_timer);

    %% ------------------------------------------------------------
    % Stage 4: Refit on the Complete Outer Training Set
    %% ------------------------------------------------------------

    refit_timer = tic;

    model = local_base_fit( ...
        X, y, K, opts.reliability_seed, opts);

    model = local_partition(model, c_star);

    refit_time = toc(refit_timer);

    %% Model Diagnostics

    model.c = c_star;

    model.selected_c = c_star;

    model.best_accuracy = scores(c_star);

    model.candidate_count = numel(evaluated_candidates);

    model.coarse_candidates = coarse_candidates;

    model.fine_candidates = fine_candidates;

    model.evaluated_candidates = evaluated_candidates;

    model.candidate_scores = scores;

    model.inner_train_indices = inner_train_indices;

    model.inner_eval_indices = inner_eval_indices;

    model.validation_passed = validation_passed;

    model.selection_time = selection_time;

    model.refit_time = refit_time;

    model.total_internal_time = toc(total_timer);

    model.weight_mode = 'W4';

    model.validation_protocol = ...
        'Nested stratified cross-validation';

end

%% ================================================================
% Function 4: Candidate Configuration Evaluation
%% ================================================================

function score = local_candidate_score( ...
    c, inner_models, inner_BPA, inner_labels, K)

    Ls = numel(inner_models);

    fold_accuracy = zeros(Ls, 1);

    for l = 1:Ls

        model = local_partition(inner_models{l}, c);

        BPAs = inner_BPA{l};

        y_val = inner_labels{l};

        n_val = numel(y_val);

        predictions = zeros(n_val, 1);

        for j = 1:n_val

            CBPA = BPAs{j};

            compressed_CBPA = model.W * CBPA;

            compressed_CBPA = ...
                normalize_bpa_matrix(compressed_CBPA);

            m_final = fuse_bpas(compressed_CBPA, K);

            betP = bpa_to_ppt(m_final, K);

            [~, predictions(j)] = max(betP);

        end

        fold_accuracy(l) = ...
            mean(predictions == y_val);

    end

    % Equal contribution of the inner validation folds.
    score = mean(fold_accuracy);

end

%% ================================================================
% Function 5: Base AH-CWEC Model Estimation
%
% Weighting:
%   OOF Balanced Accuracy + MI
%
% Topology:
%   Absolute Kendall correlation
%   Average linkage
%% ================================================================

function model = local_base_fit(X, y, K, seed, opts)

    model = local_weight_model( ...
        X, y, K, seed, opts);

    d = size(X, 2);

    if d == 1

        model.Z = zeros(0, 3);

        return;

    end

    R = corr( ...
        X, ...
        'Type', 'Kendall', ...
        'Rows', 'pairwise');

    R(~isfinite(R)) = 0;

    R = max(-1, min(1, R));

    R(1:d+1:end) = 1;

    D = 1 - abs(R);

    D = (D + D.') / 2;

    D = max(0, min(1, D));

    D(1:d+1:end) = 0;

    model.Z = linkage( ...
        squareform(D), 'average');

    model.correlation_type = 'Kendall';

    model.linkage_method = 'average';

end

%% ================================================================
% Function 6: OOF Balanced Accuracy + MI Weighting
%% ================================================================

function model = local_weight_model(X, y, K, seed, opts)

    [N, d] = size(X);

    y = y(:);

    old_rng = rng;

    rng_cleanup = onCleanup(@() rng(old_rng)); %#ok<NASGU>

    rng(seed, 'twister');

    class_counts = accumarray(y, 1, [K, 1]);

    Lr = min( ...
        opts.reliability_folds, min(class_counts));

    assert(Lr >= 2, ...
        'Insufficient samples for OOF reliability estimation.');

    %% ------------------------------------------------------------
    % Step 1: OOF Maximum-Likelihood Predictions
    %% ------------------------------------------------------------

    cv_rel = cvpartition(y, 'KFold', Lr);

    oof_predictions = zeros(N, d);

    oof_assignment = zeros(N, 1);

    for l = 1:cv_rel.NumTestSets

        train_idx = training(cv_rel, l);
        val_idx = test(cv_rel, l);

        assert(~any(train_idx & val_idx), ...
            'Reliability CV overlap.');

        [mu, sd] = local_gaussian( ...
            X(train_idx, :), ...
            y(train_idx), ...
            K);

        X_val = X(val_idx, :);

        n_val = size(X_val, 1);

        best_log_likelihood = -inf(n_val, d);

        fold_predictions = ones(n_val, d);

        for k = 1:K

            % Gaussian log-density.
            % Class-independent constants are omitted.

            log_likelihood = ...
                -0.5 * ((X_val-mu(k, :))./sd(k, :)).^2 ...
                -log(sd(k, :));

            better = ...
                log_likelihood > best_log_likelihood;

            best_log_likelihood(better) = ...
                log_likelihood(better);

            fold_predictions(better) = k;

        end

        oof_predictions(val_idx, :) = ...
            fold_predictions;

        oof_assignment(val_idx) = l;

    end

    assert(all(oof_assignment > 0), ...
        'Incomplete OOF reliability predictions.');

    %% ------------------------------------------------------------
    % Step 2: OOF Balanced Accuracy
    %% ------------------------------------------------------------

    alpha = zeros(1, d);

    for k = 1:K

        idx = y == k;

        class_recall = mean( ...
            oof_predictions(idx, :) == k, 1);

        alpha = alpha + class_recall / K;

    end

    alpha = alpha(:);

    %% ------------------------------------------------------------
    % Step 3: Mutual Information
    %% ------------------------------------------------------------

    B = opts.mi_bins;

    Q_raw = zeros(d, 1);

    for v = 1:d

        x = X(:, v);

        xmin = min(x);
        xmax = max(x);

        if xmin == xmax

            Q_raw(v) = 0;

            continue;

        end

        edges = linspace( ...
            xmin-eps, xmax+eps, B+1);

        [~, bin] = histc(x, edges);

        bin(bin == B+1) = B;

        assert(all(bin >= 1 & bin <= B), ...
            'Invalid mutual information bin.');

        % Empirical joint distribution p(b,k)

        p_joint = accumarray( ...
            [bin(:), y], ...
            1, ...
            [B, K]) / N;

        p_feature = sum(p_joint, 2);

        p_class = sum(p_joint, 1);

        p_independent = p_feature * p_class;

        valid = p_joint > 0;

        Q_raw(v) = sum( ...
            p_joint(valid) .* ...
            log2( ...
                p_joint(valid) ./ ...
                p_independent(valid)));

    end

    %% ------------------------------------------------------------
    % Step 4: Normalize MI Scores
    %% ------------------------------------------------------------

    Q_min = min(Q_raw);
    Q_max = max(Q_raw);

    if Q_max > Q_min

        Q_f = ...
            (Q_raw-Q_min)/(Q_max-Q_min);

    else

        Q_f = ones(d, 1);

    end

    %% ------------------------------------------------------------
    % Step 5: Joint Feature Weight
    %% ------------------------------------------------------------

    base_w = ...
        (alpha + opts.epsilon) .* ...
        (Q_f + opts.epsilon);

    assert(all(isfinite(base_w) & base_w > 0), ...
        'Invalid W4 feature weights.');

    %% ------------------------------------------------------------
    % Step 6: Final Gaussian Parameters
    %% ------------------------------------------------------------

    [means, stds] = local_gaussian(X, y, K);

    %% Model Output

    model = struct();

    model.K = K;

    model.means = means;
    model.stds = stds;

    model.alpha_f = alpha;

    model.Q_raw = Q_raw;
    model.Q_f = Q_f;

    model.base_w = base_w;

    model.normalized_weights = ...
        base_w / sum(base_w);

    model.oof_assignment = oof_assignment;

    model.oof_accuracy = mean( ...
        oof_predictions == y, 1).';

    model.oof_balanced_accuracy = alpha;

    model.reliability_folds = Lr;

    model.reliability_seed = seed;

    model.weight_mode = 'W4';

end

%% ================================================================
% Function 7: Exact Cluster Partition
%
% Execute exactly d-c hierarchical merges.
% This avoids ambiguity caused by tied linkage heights.
%% ================================================================

function model = local_partition(model, c)

    d = numel(model.base_w);

    assert(c >= 1 && c <= d && c == floor(c), ...
        'Invalid cluster number.');

    Z = model.Z;

    ids = (1:d).';

    representatives = zeros(2*d-1, 1);

    representatives(1:d) = (1:d).';

    num_merges = d-c;

    for i = 1:num_merges

        a = representatives(Z(i, 1));
        b = representatives(Z(i, 2));

        ids(ids == b) = a;

        representatives(d+i) = a;

    end

    [~, ~, cluster_id] = unique(ids, 'sorted');

    assert(numel(unique(cluster_id)) == c, ...
        'Exact hierarchical partition failed.');

    %% Local Weight Normalization

    w = model.base_w(:);

    cluster_weight_sum = accumarray( ...
        cluster_id, w, [c, 1]);

    local_weights = ...
        w ./ cluster_weight_sum(cluster_id);

    %% Sparse Compression Matrix
    %
    % Row q represents cluster q.
    % Column v represents feature v.

    W = sparse( ...
        cluster_id, ...
        (1:d).', ...
        local_weights, ...
        c, d);

    assert(all(abs(full(sum(W, 2))-1) < 1e-10), ...
        'Cluster weights are not normalized.');

    model.W = W;

    model.cluster_id = cluster_id;

    model.local_weights = local_weights;

    model.c = c;

    model.members = cell(c, 1);

    for q = 1:c

        model.members{q} = find(cluster_id == q);

    end

end

%% ================================================================
% Function 8: Stratified Evaluation Subset
%% ================================================================

function selected = stratified_cap(indices, y, K, cap)

    indices = indices(:);

    N = numel(indices);

    if N <= cap

        selected = indices;

        return;

    end

    counts = accumarray( ...
        y(indices), 1, [K, 1]);

    target = cap * counts / N;

    minimum_quota = double(counts > 0);

    quota = min( ...
        counts, max(minimum_quota, floor(target)));

    while sum(quota) < cap

        remainder = target-quota;

        remainder(quota >= counts) = -inf;

        [~, k] = max(remainder);

        quota(k) = quota(k)+1;

    end

    while sum(quota) > cap

        remainder = quota-target;

        remainder(quota <= minimum_quota) = -inf;

        [~, k] = max(remainder);

        quota(k) = quota(k)-1;

    end

    selected = [];

    for k = 1:K

        ids = indices(y(indices) == k);

        if quota(k) > 0

            chosen = ids(randperm( ...
                numel(ids), quota(k)));

            selected = [selected; chosen(:)]; %#ok<AGROW>

        end

    end

    selected = sort(selected);

    assert(numel(selected) == cap, ...
        'Invalid stratified evaluation subset size.');

end

%% ================================================================
% Function 9: Gaussian Parameter Estimation
%% ================================================================

function [means, stds] = local_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);

    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        assert(~isempty(Xk), ...
            'Missing class in Gaussian fitting subset.');

        means(k, :) = mean(Xk, 1);

        stds(k, :) = std(Xk, 0, 1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end

%% ================================================================
% Function 10: BPA Generation
%% ================================================================

function BPA_all = local_make_bpas(X, means, stds, K)

    [N, d] = size(X);

    nF = 2^K-1;

    BPA_all = cell(N, 1);

    for j = 1:N

        CBPA = zeros(d, nF);

        for v = 1:d

            scores = normpdf( ...
                X(j, v), ...
                means(:, v), ...
                stds(:, v));

            scores = scores(:).';

            score_sum = sum(scores);

            if ~isfinite(score_sum) || score_sum <= 1e-12

                probs = ones(1, K)/K;

            else

                probs = scores/score_sum;

            end

            bpa_val = Gaussian_BPA(K, probs);

            bpa_val = bpa_val(:).';

            assert(numel(bpa_val) == nF, ...
                'Gaussian_BPA output dimension mismatch.');

            CBPA(v, :) = normalize_bba_local(bpa_val);

        end

        BPA_all{j} = CBPA;

    end

end

%% ================================================================
% Function 11: Normalize BPA Matrix
%% ================================================================

function M = normalize_bpa_matrix(M)

    for i = 1:size(M, 1)

        M(i, :) = normalize_bba_local(M(i, :));

    end

end

%% ================================================================
% Function 12: Normalize BPA
%% ================================================================

function m = normalize_bba_local(m)

    m = real(m(:).');

    m = max(m, 0);

    s = sum(m);

    if ~isfinite(s) || s <= 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end

%% ================================================================
% Function 13: Dempster Combination
%% ================================================================

function m_final = fuse_bpas(M, K)

    if isempty(M)

        error('Empty BPA matrix.');

    end

    if size(M, 2) ~= 2^K-1

        error('Invalid BPA matrix dimension.');

    end

    m_final = normalize_bba_local(M(1, :));

    for i = 2:size(M, 1)

        m_final = DS_matrix_combination( ...
            K, ...
            m_final, ...
            normalize_bba_local(M(i, :)));

        m_final = m_final(:).';

    end

    m_final = normalize_bba_local(m_final);

end

%% ================================================================
% Function 14: Pignistic Probability Transformation
%
% Focal order:
%   Cardinality ascending, followed by nchoosek order.
%% ================================================================

function betP = bpa_to_ppt(m, K)

    persistent cached_K cached_P;

    nF = 2^K-1;

    m = normalize_bba_local(m);

    assert(numel(m) == nF, ...
        'Invalid BPA dimension for PPT.');

    if isempty(cached_K) || cached_K ~= K

        P = zeros(nF, K);

        idx = 1;

        for card = 1:K

            subsets = nchoosek(1:K, card);

            for i = 1:size(subsets, 1)

                P(idx, subsets(i, :)) = 1/card;

                idx = idx+1;

            end

        end

        cached_K = K;

        cached_P = P;

    end

    betP = m * cached_P;

    s = sum(betP);

    if ~isfinite(s) || s <= 1e-12

        betP = ones(1, K)/K;

    else

        betP = betP/s;

    end

end

%% ================================================================
% Function 15: Multiclass Brier Score
%% ================================================================

function score = compute_brier(P, y, K)

    N = numel(y);

    Y = zeros(N, K);

    idx = sub2ind( ...
        [N, K], (1:N).', y(:));

    Y(idx) = 1;

    score = mean(sum((P-Y).^2, 2));

end

%% ================================================================
% Function 16: Balanced Accuracy and Macro-F1
%% ================================================================

function [BA, MacroF1] = classification_metrics( ...
    y_true, y_pred, K)

    C = confusionmat( ...
        y_true(:), ...
        y_pred(:), ...
        'Order', (1:K).');

    recall = zeros(K, 1);

    f1 = zeros(K, 1);

    for k = 1:K

        TP = C(k, k);

        FN = sum(C(k, :))-TP;

        FP = sum(C(:, k))-TP;

        if TP+FN > 0

            recall(k) = TP/(TP+FN);

        end

        if 2*TP+FP+FN > 0

            f1(k) = 2*TP/(2*TP+FP+FN);

        end

    end

    BA = mean(recall);

    MacroF1 = mean(f1);

end

%% ================================================================
% Function 17: Ranking with Missing Values
%% ================================================================

function ranks = rank_with_missing(values)

    ranks = nan(size(values));

    valid_idx = find(isfinite(values));

    if isempty(valid_idx)
        return;
    end

    ranks(valid_idx) = tiedrank(-values(valid_idx));

end

%% ================================================================
% Function 18: Numeric Result Table
%% ================================================================

function T = make_metric_table( ...
    values, method_names, dataset_names)

    T = array2table( ...
        values.', ...
        'VariableNames', dataset_names);

    T = addvars( ...
        T, ...
        string(method_names), ...
        'Before', 1, ...
        'NewVariableNames', 'Method');

end

%% ================================================================
% Function 19: Paired Wilcoxon Signed-Rank Test
%% ================================================================

function p = paired_signedrank(delta)

    delta = delta(isfinite(delta));

    if numel(delta) < 2

        p = NaN;

        return;

    end

    delta(abs(delta) <= 1e-10) = 0;

    if all(delta == 0)

        p = 1;

        return;

    end

    p = signrank(delta, 0, 'method', 'exact');

end

%% ================================================================
% Function 20: Holm Multiple-Comparison Adjustment
%% ================================================================

function adjusted = holm_adjust(p)

    adjusted = nan(size(p));

    valid_idx = find(isfinite(p));

    if isempty(valid_idx)
        return;
    end

    p_valid = p(valid_idx);

    [p_sorted, order] = sort(p_valid);

    M = numel(p_sorted);

    p_adjusted = zeros(M, 1);

    for i = 1:M

        p_adjusted(i) = ...
            min(1, (M-i+1)*p_sorted(i));

    end

    p_adjusted = cummax(p_adjusted);

    adjusted(valid_idx(order)) = p_adjusted;

end