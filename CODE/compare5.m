%% ================================================================
% Experiment A: Comparison of Validation Strategies
%
% Methods:
%   1. AH-CWEC-Original
%   2. AH-CWEC-Holdout
%   3. AH-CWEC-Nested
%
% Outer CV: Stratified 5-fold, 50 runs
% Inner Holdout: 80% training + 20% validation
% Inner Nested CV: Stratified 3-fold
%% ================================================================

clear;
clc;
close all;

%% 1. Experimental Configuration

num_runs = 50;
Kfold = 5;
base_seed = 2026;

run_seeds = base_seed + (0:num_runs-1);

mode = 'default';
sim_mode = 'exact';

method_names = {
    'AH-CWEC-Original'
    'AH-CWEC-Holdout'
    'AH-CWEC-Nested'
};

method_functions = {
    @ClusterCompress_Original
    @ClusterCompress
    @ClusterCompress_Nested
};

num_methods = numel(method_names);

opts = struct( ...
    'inner_ratio', 0.20, ...
    'inner_folds', 3, ...
    'max_eval_samples', 250, ...
    'num_coarse_steps', 12, ...
    'fine_radius', 2, ...
    'inner_seed', []);

%% 2. Dataset Configuration

code_dir = fileparts(mfilename('fullpath'));

data_dir = code_dir;
output_dir = code_dir;

addpath(genpath(code_dir));

datasets = {
    'Iris',             'iris.xlsx'
    'Seeds',            'seeds.xlsx'
    'Wine',             'wine.xlsx'
    'Balance',          'balance.xlsx'
    'Diabetes',         'diabetes.xlsx'
    'Haberman',         'haberman.xlsx'
    'Liver-disorders',  'liver-disorders.xlsx'
    'Planning',         'planning.xlsx'
    'Sonar',            'sonar.xlsx'
    'Soybean',          'soybean.xlsx'
};

num_datasets = size(datasets, 1);

% Uncomment for a preliminary test:
% datasets = datasets(1, :);
% num_datasets = size(datasets, 1);
% num_runs = 1;

excel_file = fullfile(output_dir, ...
    'Experiment_Validation.xlsx');

mat_file = fullfile(output_dir, ...
    'Experiment_Validation.mat');

%% 3. Check Dependencies

required_functions = {
    'ClusterCompress_Original'
    'ClusterCompress'
    'ClusterCompress_Nested'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required_functions)

    if exist(required_functions{i}, 'file') == 0

        error('Missing dependency: %s.m', ...
            required_functions{i});

    end

end

%% 4. Initialize Result Containers

% Dimensions:
% Dataset x Method x Run x Fold

result_size = [
    num_datasets, num_methods, num_runs, Kfold
];

all_accuracy = nan(result_size);
all_selected_c = nan(result_size);
all_compression = nan(result_size);
all_runtime = nan(result_size);

all_inner_accuracy = nan(result_size);
all_selection_time = nan(result_size);
all_refit_time = nan(result_size);
all_num_candidates = nan(result_size);

all_validation = cell(result_size);

all_outer_train_indices = cell( ...
    num_datasets, num_runs, Kfold);

all_outer_test_indices = cell( ...
    num_datasets, num_runs, Kfold);

dataset_info = zeros(num_datasets, 3);

fprintf('\n');
fprintf('====================================================\n');
fprintf('Experiment A: Validation Strategy Comparison\n');
fprintf('====================================================\n');
fprintf('Datasets    : %d\n', num_datasets);
fprintf('Methods     : %d\n', num_methods);
fprintf('Runs        : %d\n', num_runs);
fprintf('Outer folds : %d\n', Kfold);
fprintf('Inner folds : %d\n', opts.inner_folds);
fprintf('====================================================\n');

%% 5. Main Experiment

for ds = 1:num_datasets

    dataset_name = datasets{ds, 1};

    dataset_file = fullfile( ...
        data_dir, datasets{ds, 2});

    fprintf('\n====================================================\n');
    fprintf('Dataset [%d/%d]: %s\n', ...
        ds, num_datasets, dataset_name);
    fprintf('====================================================\n');

    %% 5.1 Load dataset

    if ~isfile(dataset_file)

        error('Dataset not found: %s', dataset_file);

    end

    [X, y, K] = load_dataset(dataset_file);

    [N, d] = size(X);

    dataset_info(ds, :) = [N, d, K];

    fprintf('Samples  : %d\n', N);
    fprintf('Features : %d\n', d);
    fprintf('Classes  : %d\n', K);

    class_counts = accumarray(y, 1, [K, 1]);

    if any(class_counts < Kfold)

        error(['Each class must contain at least %d ' ...
               'samples for outer stratified CV.'], Kfold);

    end

    %% 5.2 Repeated outer cross-validation

    for run = 1:num_runs

        rng(run_seeds(run), 'twister');

        outer_cv = cvpartition(y, 'KFold', Kfold);

        for fold = 1:Kfold

            %% Outer training and test sets

            train_idx = find(training(outer_cv, fold));
            test_idx = find(test(outer_cv, fold));

            assert(isempty(intersect(train_idx, test_idx)), ...
                'Outer training/test overlap.');

            all_outer_train_indices{ds, run, fold} = ...
                train_idx;

            all_outer_test_indices{ds, run, fold} = ...
                test_idx;

            X_train = X(train_idx, :);
            y_train = y(train_idx);

            X_test = X(test_idx, :);
            y_test = y(test_idx);

            %% Shared Gaussian parameter estimation and test BPAs

            t_common = tic;

            [means, stds] = estimate_gaussian( ...
                X_train, y_train, K);

            CBPA_test = generate_bpas( ...
                X_test, means, stds, K);

            common_time = toc(t_common);

            %% Independent seed for inner validation

            fold_opts = opts;

            fold_opts.inner_seed = ...
                base_seed + 10000 + ...
                (run-1)*Kfold + fold;

            %% Compare the three validation protocols

            for m = 1:num_methods

                method_func = method_functions{m};

                try

                    %% Model training

                    t_train = tic;

                    model = method_func( ...
                        'train', ...
                        X_train, y_train, ...
                        means, stds, K, ...
                        mode, 'auto', sim_mode, ...
                        fold_opts);

                    train_time = toc(t_train);

                    %% Validation protocol audit

                    audit_validation( ...
                        model, m, ...
                        numel(train_idx), ...
                        train_idx, test_idx);

                    %% Test prediction

                    t_test = tic;

                    predictions = zeros(numel(y_test), 1);

                    for n = 1:numel(y_test)

                        B_cluster = method_func( ...
                            'compress', ...
                            CBPA_test{n}, model);

                        predictions(n) = ...
                            fuse_and_predict(B_cluster, K);

                    end

                    test_time = toc(t_test);

                    %% Store performance

                    all_accuracy(ds, m, run, fold) = ...
                        mean(predictions == y_test)*100;

                    all_selected_c(ds, m, run, fold) = ...
                        model.c;

                    all_compression(ds, m, run, fold) = ...
                        (1-model.c/d)*100;

                    all_runtime(ds, m, run, fold) = ...
                        common_time + train_time + test_time;

                    %% Store validation information

                    all_inner_accuracy(ds, m, run, fold) = ...
                        model.inner_val_accuracy*100;

                    all_selection_time(ds, m, run, fold) = ...
                        model.selection_time;

                    all_refit_time(ds, m, run, fold) = ...
                        model.refit_time;

                    v = model.validation;

                    candidates = unique([ ...
                        v.coarse_candidates(:); ...
                        v.fine_candidates(:)]);

                    all_num_candidates(ds, m, run, fold) = ...
                        numel(candidates);

                    all_validation{ds, m, run, fold} = v;

                catch ME

                    fprintf('\nExperiment failed:\n');

                    fprintf('Dataset : %s\n', dataset_name);
                    fprintf('Method  : %s\n', method_names{m});
                    fprintf('Run     : %d\n', run);
                    fprintf('Fold    : %d\n', fold);
                    fprintf('Reason  : %s\n', ME.message);

                    rethrow(ME);

                end

            end

        end

        %% Print current run results

        fprintf('Run %02d/%02d | ', run, num_runs);

        for m = 1:num_methods

            run_acc = mean(reshape( ...
                all_accuracy(ds, m, run, :), [], 1));

            run_c = mean(reshape( ...
                all_selected_c(ds, m, run, :), [], 1));

            fprintf('%s: %.2f%% (c=%.2f)', ...
                method_names{m}, run_acc, run_c);

            if m < num_methods
                fprintf(' | ');
            end

        end

        fprintf('\n');

    end

    %% 5.3 Dataset-level summary

    fprintf('\nSummary: %s\n', dataset_name);
    fprintf('----------------------------------------------------\n');

    for m = 1:num_methods

        acc = reshape( ...
            all_accuracy(ds, m, :, :), ...
            num_runs, Kfold);

        run_acc = mean(acc, 2);

        c = reshape( ...
            all_selected_c(ds, m, :, :), [], 1);

        cr = reshape( ...
            all_compression(ds, m, :, :), [], 1);

        runtime = reshape( ...
            all_runtime(ds, m, :, :), [], 1);

        fprintf('%-22s | Acc: %6.2f +/- %.2f%%\n', ...
            method_names{m}, ...
            mean(run_acc), std(run_acc));

        fprintf('                       | c: %.2f +/- %.2f\n', ...
            mean(c), std(c));

        fprintf('                       | Compression: %.2f%%\n', ...
            mean(cr));

        fprintf('                       | Runtime: %.6f s\n', ...
            mean(runtime));

    end

end

%% 6. Calculate Final Statistics

% Accuracy is aggregated over the five outer folds first,
% followed by mean and standard deviation over repeated runs.
%
% Cluster number, compression ratio and runtime are summarized
% over all outer folds.

all_run_accuracy = mean(all_accuracy, 4);

mean_accuracy = mean(all_run_accuracy, 3);
std_accuracy = std(all_run_accuracy, 0, 3);

mean_c = zeros(num_datasets, num_methods);
std_c = zeros(num_datasets, num_methods);

mean_compression = zeros(num_datasets, num_methods);

mean_runtime = zeros(num_datasets, num_methods);
std_runtime = zeros(num_datasets, num_methods);

mean_inner_accuracy = zeros(num_datasets, num_methods);

mean_selection_time = zeros(num_datasets, num_methods);
mean_refit_time = zeros(num_datasets, num_methods);
mean_num_candidates = zeros(num_datasets, num_methods);

for ds = 1:num_datasets

    for m = 1:num_methods

        c = reshape( ...
            all_selected_c(ds, m, :, :), [], 1);

        cr = reshape( ...
            all_compression(ds, m, :, :), [], 1);

        rt = reshape( ...
            all_runtime(ds, m, :, :), [], 1);

        va = reshape( ...
            all_inner_accuracy(ds, m, :, :), [], 1);

        st = reshape( ...
            all_selection_time(ds, m, :, :), [], 1);

        ft = reshape( ...
            all_refit_time(ds, m, :, :), [], 1);

        nc = reshape( ...
            all_num_candidates(ds, m, :, :), [], 1);

        mean_c(ds, m) = mean(c);
        std_c(ds, m) = std(c);

        mean_compression(ds, m) = mean(cr);

        mean_runtime(ds, m) = mean(rt);
        std_runtime(ds, m) = std(rt);

        mean_inner_accuracy(ds, m) = mean(va, 'omitnan');

        mean_selection_time(ds, m) = mean(st);
        mean_refit_time(ds, m) = mean(ft);

        mean_num_candidates(ds, m) = mean(nc);

    end

end

%% 7. Display Overall Results

fprintf('\n====================================================\n');
fprintf('Overall Accuracy Comparison (%%)\n');
fprintf('====================================================\n');

fprintf('%-18s %18s %18s %18s\n', ...
    'Dataset', 'Original', 'Holdout', 'Nested');

for ds = 1:num_datasets

    fprintf('%-18s', datasets{ds, 1});

    for m = 1:num_methods

        result = sprintf('%.2f +/- %.2f', ...
            mean_accuracy(ds, m), ...
            std_accuracy(ds, m));

        fprintf(' %18s', result);

    end

    fprintf('\n');

end

fprintf('%-18s', 'Average');

for m = 1:num_methods

    fprintf(' %18.4f', mean(mean_accuracy(:, m)));

end

fprintf('\n');

fprintf('\n====================================================\n');
fprintf('Average Selected Cluster Numbers\n');
fprintf('====================================================\n');

fprintf('%-18s %12s %12s %12s\n', ...
    'Dataset', 'Original', 'Holdout', 'Nested');

for ds = 1:num_datasets

    fprintf('%-18s %12.3f %12.3f %12.3f\n', ...
        datasets{ds, 1}, ...
        mean_c(ds, 1), ...
        mean_c(ds, 2), ...
        mean_c(ds, 3));

end

fprintf('\n====================================================\n');
fprintf('Mean Performance across Datasets\n');
fprintf('====================================================\n');

for m = 1:num_methods

    fprintf('\n%s\n', method_names{m});

    fprintf('Accuracy        : %.4f%%\n', ...
        mean(mean_accuracy(:, m)));

    fprintf('Compression     : %.4f%%\n', ...
        mean(mean_compression(:, m)));

    fprintf('Runtime         : %.6f s/fold\n', ...
        mean(mean_runtime(:, m)));

    fprintf('Selection time  : %.6f s/fold\n', ...
        mean(mean_selection_time(:, m)));

    fprintf('Candidate count : %.2f\n', ...
        mean(mean_num_candidates(:, m)));

end

%% 8. Export Excel Results

if isfile(excel_file)
    delete(excel_file);
end

method_columns = {
    'Original', 'Holdout', 'Nested'
};

dataset_names = datasets(:, 1);

%% 8.1 Main comparison table

num_rows = num_datasets*num_methods;

summary_dataset = cell(num_rows, 1);
summary_method = cell(num_rows, 1);

summary_values = zeros(num_rows, 13);

r = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        r = r+1;

        summary_dataset{r} = dataset_names{ds};
        summary_method{r} = method_names{m};

        summary_values(r, :) = [
            dataset_info(ds, 1), ...
            dataset_info(ds, 2), ...
            dataset_info(ds, 3), ...
            mean_accuracy(ds, m), ...
            std_accuracy(ds, m), ...
            mean_c(ds, m), ...
            std_c(ds, m), ...
            mean_compression(ds, m), ...
            mean_runtime(ds, m), ...
            std_runtime(ds, m), ...
            mean_inner_accuracy(ds, m), ...
            mean_selection_time(ds, m), ...
            mean_num_candidates(ds, m)
        ];

    end

end

summary_table = table( ...
    summary_dataset, summary_method, ...
    'VariableNames', {'Dataset', 'Method'});

numeric_table = array2table(summary_values, ...
    'VariableNames', {
        'Samples'
        'Features'
        'Classes'
        'Accuracy_Mean'
        'Accuracy_SD'
        'Cluster_Mean'
        'Cluster_SD'
        'Compression_Percent'
        'Runtime_Mean_s'
        'Runtime_SD_s'
        'Inner_Accuracy_Percent'
        'Selection_Time_s'
        'Candidate_Count'
    });

summary_table = [summary_table, numeric_table];

writetable(summary_table, excel_file, ...
    'Sheet', 'Summary');

%% 8.2 Individual metric tables

metric_names = {
    'Mean Accuracy'
    'Std Accuracy'
    'Mean Cluster Number'
    'Std Cluster Number'
    'Compression Ratio'
    'Runtime'
    'Inner Accuracy'
    'Selection Time'
    'Refit Time'
    'Candidate Count'
};

metric_values = {
    mean_accuracy
    std_accuracy
    mean_c
    std_c
    mean_compression
    mean_runtime
    mean_inner_accuracy
    mean_selection_time
    mean_refit_time
    mean_num_candidates
};

for i = 1:numel(metric_names)

    T = array2table(metric_values{i}, ...
        'VariableNames', method_columns);

    T = addvars(T, dataset_names, ...
        'Before', 1, ...
        'NewVariableNames', 'Dataset');

    writetable(T, excel_file, ...
        'Sheet', metric_names{i});

end

%% 8.3 Publication-ready comparison table

paper_results = cell(num_datasets, num_methods);

for ds = 1:num_datasets

    for m = 1:num_methods

        paper_results{ds, m} = sprintf( ...
            '%.2f +/- %.2f', ...
            mean_accuracy(ds, m), ...
            std_accuracy(ds, m));

    end

end

paper_table = cell2table(paper_results, ...
    'VariableNames', method_columns);

paper_table = addvars(paper_table, dataset_names, ...
    'Before', 1, ...
    'NewVariableNames', 'Dataset');

writetable(paper_table, excel_file, ...
    'Sheet', 'Accuracy Comparison');

%% 8.4 Fold-level experimental records

num_records = num_datasets*num_methods*num_runs*Kfold;

record_dataset = cell(num_records, 1);
record_method = cell(num_records, 1);

record_values = zeros(num_records, 13);

r = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        for run = 1:num_runs

            for fold = 1:Kfold

                r = r+1;

                record_dataset{r} = dataset_names{ds};
                record_method{r} = method_names{m};

                v = all_validation{ds, m, run, fold};

                record_values(r, :) = [
                    run, ...
                    fold, ...
                    run_seeds(run), ...
                    v.inner_seed, ...
                    all_accuracy(ds, m, run, fold), ...
                    all_selected_c(ds, m, run, fold), ...
                    all_compression(ds, m, run, fold), ...
                    all_runtime(ds, m, run, fold), ...
                    all_inner_accuracy(ds, m, run, fold), ...
                    all_selection_time(ds, m, run, fold), ...
                    all_refit_time(ds, m, run, fold), ...
                    all_num_candidates(ds, m, run, fold), ...
                    calculate_overlap(v, m)
                ];

            end

        end

    end

end

audit_table = table( ...
    record_dataset, record_method, ...
    'VariableNames', {'Dataset', 'Method'});

audit_numeric = array2table(record_values, ...
    'VariableNames', {
        'Run'
        'Fold'
        'Outer_Seed'
        'Inner_Seed'
        'Test_Accuracy'
        'Selected_c'
        'Compression_Percent'
        'Runtime_s'
        'Inner_Accuracy'
        'Selection_Time_s'
        'Refit_Time_s'
        'Candidate_Count'
        'Training_Evaluation_Overlap'
    });

audit_table = [audit_table, audit_numeric];

writetable(audit_table, excel_file, ...
    'Sheet', 'Fold Records');

%% 8.5 Dataset information

dataset_table = array2table(dataset_info, ...
    'VariableNames', {
        'Samples', 'Features', 'Classes'
    });

dataset_table = addvars(dataset_table, dataset_names, ...
    'Before', 1, ...
    'NewVariableNames', 'Dataset');

writetable(dataset_table, excel_file, ...
    'Sheet', 'Dataset Information');

%% 9. Save Complete MAT Results

save(mat_file, ...
    'datasets', ...
    'dataset_info', ...
    'method_names', ...
    'num_runs', ...
    'Kfold', ...
    'base_seed', ...
    'run_seeds', ...
    'opts', ...
    'all_accuracy', ...
    'all_run_accuracy', ...
    'all_selected_c', ...
    'all_compression', ...
    'all_runtime', ...
    'all_inner_accuracy', ...
    'all_selection_time', ...
    'all_refit_time', ...
    'all_num_candidates', ...
    'all_validation', ...
    'all_outer_train_indices', ...
    'all_outer_test_indices', ...
    'mean_accuracy', ...
    'std_accuracy', ...
    'mean_c', ...
    'std_c', ...
    'mean_compression', ...
    'mean_runtime', ...
    'std_runtime', ...
    'mean_inner_accuracy', ...
    'mean_selection_time', ...
    'mean_refit_time', ...
    'mean_num_candidates', ...
    'summary_table', ...
    'audit_table', ...
    '-v7.3');

fprintf('\n====================================================\n');
fprintf('Experiment completed successfully.\n');
fprintf('Excel results: %s\n', excel_file);
fprintf('MAT results  : %s\n', mat_file);
fprintf('====================================================\n');


%% ================================================================
% Local Functions
%% ================================================================

%% 1. Dataset Loading

function [X, y, K] = load_dataset(filename)

    T = readtable(filename, ...
        'VariableNamingRule', 'preserve');

    N = height(T);
    d = width(T) - 1;

    X = zeros(N, d);

    % Convert each feature column independently.
    for j = 1:d

        col = T{:, j};

        if isnumeric(col) || islogical(col)

            X(:, j) = double(col);

        else

            X(:, j) = str2double(strtrim(string(col)));

        end

        % Check invalid numerical values.
        invalid = ~isfinite(X(:, j));

        if any(invalid)

            error(['Invalid numerical values in dataset %s, ' ...
                   'feature column %d, rows: %s'], ...
                   filename, j, ...
                   mat2str(find(invalid).'));

        end

    end

    % Encode class labels.
    labels = categorical(T{:, end});

    if any(isundefined(labels))
        error('Missing class labels: %s', filename);
    end

    [~, ~, y] = unique(double(labels));

    y = y(:);

    K = numel(unique(y));

end


%% 2. Gaussian Parameter Estimation

function [means, stds] = estimate_gaussian(X, y, K)

    d = size(X, 2);

    means = zeros(K, d);
    stds = zeros(K, d);

    for k = 1:K

        Xk = X(y == k, :);

        if isempty(Xk)

            error('Class %d is absent from training data.', k);

        end

        means(k, :) = mean(Xk, 1);
        stds(k, :) = std(Xk, 0, 1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% 3. Generate Test BPAs

function CBPA_cache = generate_bpas(X, means, stds, K)

    [N, d] = size(X);

    nF = 2^K-1;

    CBPA_cache = cell(N, 1);

    for n = 1:N

        CBPA = zeros(d, nF);

        for v = 1:d

            scores = normpdf( ...
                X(n, v), means(:, v), stds(:, v));

            scores = scores(:).';

            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12

                probs = ones(1, K)/K;

            else

                probs = scores/s;

            end

            m = Gaussian_BPA(K, probs);

            CBPA(v, :) = normalize_bba(m);

        end

        CBPA_cache{n} = CBPA;

    end

end


%% 4. Dempster Combination and Classification

function pred = fuse_and_predict(B_cluster, K)

    m = B_cluster(1, :);

    for q = 2:size(B_cluster, 1)

        m = DS_matrix_combination( ...
            K, m, B_cluster(q, :));

    end

    m = normalize_bba(m);

    betP = bpa_to_ppt(m, K);

    [~, pred] = max(betP);

end


%% 5. Pignistic Probability Transformation

function betP = bpa_to_ppt(m, K)

    persistent cached_K cached_PPT

    if isempty(cached_K)

        cached_K = [];
        cached_PPT = {};

    end

    pos = find(cached_K == K, 1);

    if isempty(pos)

        nF = 2^K-1;

        T = zeros(nF, K);

        r = 1;

        for card = 1:K

            subsets = nchoosek(1:K, card);

            for i = 1:size(subsets, 1)

                T(r, subsets(i, :)) = 1/card;

                r = r+1;

            end

        end

        cached_K(end+1) = K;

        cached_PPT{end+1} = T;

        pos = numel(cached_K);

    end

    betP = m(:).'*cached_PPT{pos};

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


%% 7. Validation Protocol Audit
%
% Original:
%   Evaluation samples intentionally overlap training samples.
%
% Holdout:
%   Inner training and validation must be disjoint.
%
% Nested:
%   Training and validation must be disjoint in every inner fold.

function audit_validation( ...
    model, method_id, N, outer_train_idx, outer_test_idx)

    assert(model.c == model.selected_c, ...
        'Selected and actual cluster counts differ.');

    v = model.validation;

    if ~v.used
        return;
    end

    switch method_id

        case 1

            % Original protocol

            tr = v.inner_train_indices(:);
            va = v.inner_val_indices(:);
            ev = v.eval_indices(:);

            check_local_indices(tr, N);
            check_local_indices(va, N);
            check_local_indices(ev, N);

            assert(numel(unique(tr)) == N, ...
                'Original must fit complete outer training data.');

            assert(all(ismember(ev, va)), ...
                'Invalid Original evaluation indices.');

            assert(all(ismember(ev, tr)), ...
                'Original evaluation data should be reused.');

            assert(isempty(intersect( ...
                outer_train_idx(ev), outer_test_idx)), ...
                'Outer test leakage detected.');

        case 2

            % Independent holdout protocol

            tr = v.inner_train_indices(:);
            va = v.inner_val_indices(:);
            ev = v.eval_indices(:);

            check_independent_split( ...
                tr, va, ev, N, ...
                outer_train_idx, outer_test_idx);

        case 3

            % Nested CV protocol

            L = numel(v.inner_train_indices);

            all_val_indices = [];

            for l = 1:L

                tr = v.inner_train_indices{l}(:);
                va = v.inner_val_indices{l}(:);
                ev = v.eval_indices{l}(:);

                check_independent_split( ...
                    tr, va, ev, N, ...
                    outer_train_idx, outer_test_idx);

                all_val_indices = [
                    all_val_indices; va
                ];

            end

            assert(numel(all_val_indices) == N && ...
                   numel(unique(all_val_indices)) == N, ...
                'Nested validation folds are not exhaustive.');

    end

end


%% 8. Independent Split Verification

function check_independent_split( ...
    tr, va, ev, N, outer_train_idx, outer_test_idx)

    check_local_indices(tr, N);
    check_local_indices(va, N);
    check_local_indices(ev, N);

    assert(isempty(intersect(tr, va)), ...
        'Inner training/validation overlap detected.');

    assert(numel(union(tr, va)) == N, ...
        'Inner split does not cover outer training data.');

    assert(all(ismember(ev, va)), ...
        'Evaluation samples must belong to validation data.');

    assert(isempty(intersect(tr, ev)), ...
        'Inner training/evaluation overlap detected.');

    assert(isempty(intersect( ...
        outer_train_idx(tr), outer_test_idx)), ...
        'Outer test leakage in inner training.');

    assert(isempty(intersect( ...
        outer_train_idx(ev), outer_test_idx)), ...
        'Outer test leakage in inner evaluation.');

end


%% 9. Local Index Verification

function check_local_indices(idx, N)

    assert(all(idx >= 1 & idx <= N), ...
        'Invalid local sample indices.');

    assert(all(idx == floor(idx)), ...
        'Sample indices must be integers.');

    assert(numel(unique(idx)) == numel(idx), ...
        'Duplicated sample indices.');

end


%% 10. Calculate Training/Evaluation Overlap

function overlap = calculate_overlap(v, method_id)

    overlap = 0;

    if ~v.used
        return;
    end

    if method_id == 3

        for l = 1:numel(v.inner_train_indices)

            overlap = overlap + numel(intersect( ...
                v.inner_train_indices{l}, ...
                v.eval_indices{l}));

        end

    else

        overlap = numel(intersect( ...
            v.inner_train_indices, ...
            v.eval_indices));

    end

end