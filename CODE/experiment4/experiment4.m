%% ================================================================
% Experiment 4:
% High-Dimensional Scalability and Performance Evaluation
%
% Methods:
%   1. Full D-S
%   2. AH-CWEC-Adaptive-Spearman
%   3. AH-CWEC-Adaptive-Kendall
%   4. AH-CWEC-Exhaustive-Kendall
%
% Final AH-CWEC:
%   Reliability      : OOF Balanced Accuracy
%   Discriminability : Mutual Information
%   Topology         : Absolute Spearman / Kendall
%   Linkage          : Average
%
% Protocol:
%   Outer CV       : 20 runs x 5-fold
%   Inner CV       : 3-fold
%   Reliability CV : 3-fold
%   Runtime budget : 600 s per dataset-method
%
% Dependencies:
%   WeightedNoCluster.m (updated W4 version)
%   Gaussian_BPA.m
%   DS_matrix_combination.m
%
% Outputs:
%   Experiment4_HighDimensional_Results.xlsx
%   Experiment4_HighDimensional_RawResults.mat
%
% Runtime checks are cooperative, not hard process timeouts.
% MATLAB execution has not been independently verified.
%% ================================================================

clc;
clear;
close all;

%% 1. Experimental Configuration

num_runs = 20;

outer_Kfold = 5;
inner_Kfold = 3;
reliability_folds = 3;

base_seed = 2026;
run_seeds = base_seed+(0:num_runs-1);

inner_seed_offset = 10000;
reliability_seed_offset = 50000;

max_eval_samples = 250;

M_grid = 12;
fine_radius = 2;
threshold_tol = 1e-5;

T_max = 600;

min_folds_for_projection = 2;
min_candidates_for_projection = 2;

% Blockwise correlation calculation.
% Reduce this value if memory is limited.
block_size = 128;

mode = 'default';

opts = struct( ...
    'inner_folds',inner_Kfold, ...
    'reliability_folds',reliability_folds, ...
    'max_eval_samples',max_eval_samples, ...
    'M_grid',M_grid, ...
    'fine_radius',fine_radius, ...
    'threshold_tol',threshold_tol, ...
    'block_size',block_size, ...
    'T_max',T_max, ...
    'min_candidates_for_projection', ...
        min_candidates_for_projection);

%% 2. Dataset Configuration

datasets = {
    'Musk(V1)',      'Musk(V1).xlsx',      2;
    'Colon-cancer',  'colon-cancer.xlsx',  2;
    'Leukemia',      'leukemia.xlsx',      2
};

num_datasets = size(datasets,1);

%% 3. Method Configuration

method_names = {
    'Full D-S'
    'AH-CWEC-Adaptive-Spearman'
    'AH-CWEC-Adaptive-Kendall'
    'AH-CWEC-Exhaustive-Kendall'
};

num_methods = numel(method_names);

ID_FULL_DS = 1;
ID_ADAPTIVE_SPEARMAN = 2;
ID_ADAPTIVE_KENDALL = 3;
ID_EXHAUSTIVE_KENDALL = 4;

%% 4. Path Configuration

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);
data_dir = code_dir;

addpath(code_dir);

output_file = fullfile(parent_dir, ...
    'Experiment4_HighDimensional_Results.xlsx');

raw_mat_file = fullfile(parent_dir, ...
    'Experiment4_HighDimensional_RawResults.mat');

required_functions = {
    'WeightedNoCluster'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required_functions)

    assert(exist(required_functions{i},'file') ~= 0, ...
        'Missing dependency: %s.m',required_functions{i});

end

%% 5. Result Containers

dataset_info = zeros(num_datasets,3);

dataset_status = repmat("Pending",num_datasets,num_methods);

dataset_reason = strings(num_datasets,num_methods);

% Metrics:
%   1  Accuracy (%)
%   2  Balanced Accuracy (%)
%   3  Brier Score
%   4  Selected c
%   5  Compression (%)
%   6  Evaluated Candidates
%   7  Search Time
%   8  Refit Time
%   9  Test Time
%   10 Method-specific Total Time
%   11 Common Preprocessing Time
%   12 End-to-End Time

metric_names = {
    'Accuracy'
    'Balanced_Accuracy'
    'Brier'
    'Selected_c'
    'Compression_Percent'
    'Candidate_Count'
    'Search_Time_s'
    'Refit_Time_s'
    'Test_Time_s'
    'Method_Time_s'
    'Common_Time_s'
    'Total_Time_s'
};

num_metrics = numel(metric_names);

MEAN = nan(num_datasets,num_methods,num_metrics);
STD = nan(num_datasets,num_methods,num_metrics);

completed_folds = zeros(num_datasets,num_methods);

actual_elapsed = zeros(num_datasets,num_methods);

projected_runtime = nan(num_datasets,num_methods);

all_fold_results = cell(num_datasets,num_methods);

all_run_results = cell(num_datasets,num_methods);

all_outer_fold_assignment = cell(num_datasets,1);

all_search_records = cell(num_datasets,num_methods);

all_predictions = cell(num_datasets,num_methods);

all_probabilities = cell(num_datasets,num_methods);

all_labels = cell(num_datasets,1);

RunResultsTable = table();

fprintf('============================================================\n');
fprintf('Experiment 4: High-Dimensional Evaluation\n');
fprintf('============================================================\n');
fprintf('Outer CV       : %d-fold x %d runs\n', ...
    outer_Kfold,num_runs);
fprintf('Inner CV       : %d-fold\n',inner_Kfold);
fprintf('Reliability CV : %d-fold\n',reliability_folds);
fprintf('Weighting      : OOF Balanced Accuracy + MI\n');
fprintf('Linkage        : Average\n');
fprintf('Coarse anchors : %d\n',M_grid);
fprintf('Fine radius    : %d\n',fine_radius);
fprintf('Runtime budget : %.0f s\n',T_max);
fprintf('============================================================\n');

%% ================================================================
% 6. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    dataset_name = datasets{ds,1};

    data_file = fullfile(data_dir,datasets{ds,2});

    K = datasets{ds,3};

    [X,y] = load_dataset(data_file,K);

    [N,d] = size(X);

    dataset_info(ds,:) = [N,d,K];

    all_labels{ds} = y;

    assert(all(accumarray(y,1,[K,1]) >= outer_Kfold), ...
        'Insufficient samples for stratified CV.');

    PPT = build_ppt(K);

    fprintf('\n############################################################\n');
    fprintf('Dataset: %s\n',dataset_name);
    fprintf('Samples=%d | Features=%d | Classes=%d\n',N,d,K);
    fprintf('############################################################\n');

    %% Shared outer CV partitions

    outer_cv = cell(num_runs,1);

    fold_assignment = zeros(N,num_runs);

    for run = 1:num_runs

        rng(run_seeds(run),'twister');

        outer_cv{run} = cvpartition(y,'KFold',outer_Kfold);

        for fold = 1:outer_Kfold

            fold_assignment(test(outer_cv{run},fold),run) = fold;

        end

    end

    all_outer_fold_assignment{ds} = fold_assignment;

    %% ============================================================
    % 7. Method Loop
    %
    % Each dataset-method combination has an independent budget.
    %% ============================================================

    for m = 1:num_methods

        method_name = method_names{m};

        fprintf('\n============================================================\n');
        fprintf('%s | %s\n',dataset_name,method_name);
        fprintf('============================================================\n');

        method_timer = tic;

        FOLD = nan(num_runs,outer_Kfold,num_metrics);

        Predictions = nan(N,num_runs);

        Probabilities = nan(N,K,num_runs);

        SearchRecords = cell(num_runs,outer_Kfold);

        skipped = false;

        reason = "";

        n_completed = 0;

        %% ========================================================
        % 8. Repeated Outer CV
        %% ========================================================

        for run = 1:num_runs

            if skipped
                break;
            end

            cv = outer_cv{run};

            for fold = 1:outer_Kfold

                try

                    check_budget(method_timer,T_max);

                    %% 8.1 Outer data partition

                    tr = find(training(cv,fold));
                    te = find(test(cv,fold));

                    assert(isempty(intersect(tr,te)));
                    assert(numel(union(tr,te)) == N);

                    Xtr = X(tr,:);
                    ytr = y(tr);

                    Xte = X(te,:);
                    yte = y(te);

                    %% 8.2 Reproducible seeds

                    fold_opts = opts;

                    fold_opts.inner_seed = ...
                        base_seed+inner_seed_offset+ ...
                        (run-1)*outer_Kfold+fold;

                    fold_opts.reliability_seed = ...
                        fold_opts.inner_seed+ ...
                        reliability_seed_offset;

                    %% 8.3 Outer Gaussian parameters

                    t_common = tic;

                    [means,stds] = estimate_gaussian(Xtr,ytr,K);

                    gaussian_time = toc(t_common);

                    selected_c = NaN;
                    candidate_count = NaN;

                    search_time = 0;
                    refit_time = 0;
                    compression = 0;

                    model = [];

                    %% ============================================
                    % 9. AH-CWEC Cluster Selection
                    %% ============================================

                    if m ~= ID_FULL_DS

                        if m == ID_ADAPTIVE_SPEARMAN

                            topology = 'Spearman';
                            exhaustive = false;

                        elseif m == ID_ADAPTIVE_KENDALL

                            topology = 'Kendall';
                            exhaustive = false;

                        else

                            topology = 'Kendall';
                            exhaustive = true;

                        end

                        %% Independent nested selection

                        t_search = tic;

                        [selected_c,record] = nested_search( ...
                            Xtr,ytr,K,PPT, ...
                            topology,exhaustive, ...
                            fold_opts,method_timer);

                        search_time = toc(t_search);

                        candidate_count = numel(record.candidates);

                        record.outer_train_indices = tr;
                        record.outer_test_indices = te;

                        SearchRecords{run,fold} = record;

                        check_budget(method_timer,T_max);

                        %% Final refit on complete outer training

                        t_refit = tic;

                        base_model = fit_base_model( ...
                            Xtr,ytr,means,stds,K, ...
                            topology, ...
                            fold_opts.reliability_seed, ...
                            fold_opts,method_timer);

                        model = build_fixed_model( ...
                            base_model,selected_c);

                        refit_time = toc(t_refit);

                        compression = 100*(1-selected_c/d);

                    end

                    %% ============================================
                    % 10. Independent Outer-Test Evaluation
                    %% ============================================

                    check_budget(method_timer,T_max);

                    t_common = tic;

                    CBPA_test = generate_bpas( ...
                        Xte,means,stds,K, ...
                        method_timer,T_max);

                    common_time = gaussian_time+toc(t_common);

                    t_test = tic;

                    [pred,prob] = predict_model( ...
                        CBPA_test,model,K,PPT, ...
                        method_timer,T_max);

                    test_time = toc(t_test);

                    %% Classification performance

                    acc = 100*mean(pred == yte);

                    ba = 100*balanced_accuracy(yte,pred,K);

                    brier = brier_score(prob,yte,K);

                    method_time = ...
                        search_time+refit_time+test_time;

                    total_time = method_time+common_time;

                    check_budget(method_timer,T_max);

                    %% Store fold results

                    FOLD(run,fold,:) = reshape([
                        acc
                        ba
                        brier
                        selected_c
                        compression
                        candidate_count
                        search_time
                        refit_time
                        test_time
                        method_time
                        common_time
                        total_time
                    ],1,1,num_metrics);

                    Predictions(te,run) = pred;

                    Probabilities(te,:,run) = prob;

                    n_completed = n_completed+1;

                    fprintf(['Run %02d/%02d | Fold %d/%d | ' ...
                             'ACC=%.2f%% | c=%g | Time=%.3f s\n'], ...
                        run,num_runs,fold,outer_Kfold, ...
                        acc,selected_c,total_time);

                    %% ============================================
                    % 11. Projected Runtime Safeguard
                    %% ============================================

                    elapsed = toc(method_timer);

                    projected = elapsed/n_completed* ...
                        num_runs*outer_Kfold;

                    projected_runtime(ds,m) = projected;

                    if n_completed >= min_folds_for_projection && ...
                       n_completed < num_runs*outer_Kfold && ...
                       projected > T_max

                        error('AHCWEC:ProjectedRuntime', ...
                            ['Projected total runtime %.2f s ' ...
                             'exceeds budget %.2f s.'], ...
                            projected,T_max);

                    end

                catch ME

                    skipped = true;

                    if strcmp(ME.identifier,'AHCWEC:BudgetExceeded')

                        dataset_status(ds,m) = "Timeout";

                    elseif strcmp(ME.identifier, ...
                            'AHCWEC:ProjectedRuntime')

                        dataset_status(ds,m) = "Projected timeout";

                    else

                        dataset_status(ds,m) = "Failed";

                    end

                    reason = string(ME.message);

                    fprintf('\n[%s] %s | %s\n', ...
                        char(dataset_status(ds,m)), ...
                        dataset_name,method_name);

                    fprintf('Reason: %s\n',ME.message);

                    break;

                end

            end

        end

        %% ========================================================
        % 12. Finalize Dataset-Method Results
        %% ========================================================

        actual_elapsed(ds,m) = toc(method_timer);

        completed_folds(ds,m) = n_completed;

        if skipped

            % Do not average incomplete experimental results.

            FOLD(:) = NaN;

            Predictions(:) = NaN;
            Probabilities(:) = NaN;

            RUN = nan(num_runs,num_metrics);

            dataset_reason(ds,m) = reason;

        else

            assert(n_completed == num_runs*outer_Kfold);

            dataset_status(ds,m) = "Completed";

            RUN = reshape( ...
                mean(FOLD,2),num_runs,num_metrics);

            %% Balanced Accuracy from complete outer OOF predictions

            for run = 1:num_runs

                assert(all(ismember(Predictions(:,run),1:K)));

                RUN(run,2) = 100*balanced_accuracy( ...
                    y,Predictions(:,run),K);

            end

            MEAN(ds,m,:) = reshape( ...
                mean(RUN,1),1,1,num_metrics);

            STD(ds,m,:) = reshape( ...
                std(RUN,0,1),1,1,num_metrics);

            %% Run-level Excel records

            T = array2table(RUN, ...
                'VariableNames',metric_names);

            T = addvars(T, ...
                repmat(string(dataset_name),num_runs,1), ...
                repmat(string(method_name),num_runs,1), ...
                (1:num_runs).', ...
                'Before',1, ...
                'NewVariableNames',{'Dataset','Method','Run'});

            RunResultsTable = [RunResultsTable;T];

            fprintf('\nAccuracy          : %.2f +/- %.2f%%\n', ...
                MEAN(ds,m,1),STD(ds,m,1));

            fprintf('Balanced Accuracy : %.2f +/- %.2f%%\n', ...
                MEAN(ds,m,2),STD(ds,m,2));

            fprintf('Brier Score       : %.6f\n',MEAN(ds,m,3));

            fprintf('Selected c        : %.2f +/- %.2f\n', ...
                MEAN(ds,m,4),STD(ds,m,4));

            fprintf('Compression       : %.2f%%\n',MEAN(ds,m,5));

            fprintf('Candidates        : %.2f\n',MEAN(ds,m,6));

            fprintf('Search time/fold  : %.4f s\n',MEAN(ds,m,7));

            fprintf('Total time/fold   : %.4f s\n',MEAN(ds,m,12));

        end

        %% Save raw results

        all_fold_results{ds,m} = FOLD;

        all_run_results{ds,m} = RUN;

        all_predictions{ds,m} = Predictions;

        all_probabilities{ds,m} = Probabilities;

        all_search_records{ds,m} = SearchRecords;

        fprintf('Completed folds   : %d/%d\n', ...
            n_completed,num_runs*outer_Kfold);

        fprintf('Actual elapsed    : %.2f s\n', ...
            actual_elapsed(ds,m));

    end

end

%% ================================================================
% 13. Main Results Table
%% ================================================================

MainResultsTable = table();

RuntimeTable = table();

SearchEfficiencyTable = table();

StatusTable = table();

for ds = 1:num_datasets

    for m = 1:num_methods

        mu = reshape(MEAN(ds,m,:),1,num_metrics);

        sd = reshape(STD(ds,m,:),1,num_metrics);

        status = dataset_status(ds,m);

        reason = dataset_reason(ds,m);

        Dataset = string(datasets{ds,1});
        Method = string(method_names{m});

        Samples = dataset_info(ds,1);
        Features = dataset_info(ds,2);
        Classes = dataset_info(ds,3);

        %% Main results

        T = table( ...
            Dataset,Method,Samples,Features,Classes, ...
            format_metric(mu(1),sd(1),status,'%%'), ...
            format_metric(mu(2),sd(2),status,'%%'), ...
            mu(3), ...
            format_metric(mu(4),sd(4),status,''), ...
            format_metric(mu(5),sd(5),status,'%%'), ...
            format_metric(mu(6),sd(6),status,''), ...
            mu(12),status,reason, ...
            'VariableNames',{
            'Dataset'
            'Method'
            'Samples'
            'Features'
            'Classes'
            'Accuracy'
            'Balanced_Accuracy'
            'Brier_Score'
            'Selected_c'
            'Compression_Ratio'
            'Evaluated_Candidates'
            'Mean_Total_Runtime_s'
            'Status'
            'Reason'
            });

        MainResultsTable = [MainResultsTable;T];

        %% Runtime results

        T = table( ...
            Dataset,Method, ...
            mu(7),sd(7), ...
            mu(8),sd(8), ...
            mu(9),sd(9), ...
            mu(10),sd(10), ...
            mu(11), ...
            mu(12),sd(12), ...
            actual_elapsed(ds,m), ...
            projected_runtime(ds,m), ...
            status,reason, ...
            'VariableNames',{
            'Dataset'
            'Method'
            'Mean_Search_Time_s'
            'Std_Search_Time_s'
            'Mean_Refit_Time_s'
            'Std_Refit_Time_s'
            'Mean_Test_Time_s'
            'Std_Test_Time_s'
            'Mean_Method_Time_s'
            'Std_Method_Time_s'
            'Mean_Common_Time_s'
            'Mean_Total_Time_s'
            'Std_Total_Time_s'
            'Actual_Elapsed_s'
            'Projected_Runtime_s'
            'Status'
            'Reason'
            });

        RuntimeTable = [RuntimeTable;T];

        %% Search efficiency

        if m ~= ID_FULL_DS

            T = table( ...
                Dataset,Method,Features, ...
                mu(4),mu(5),mu(6), ...
                100*(1-mu(6)/Features), ...
                mu(7),status,reason, ...
                'VariableNames',{
                'Dataset'
                'Method'
                'Feature_Dimension'
                'Mean_Selected_c'
                'Compression_Percent'
                'Mean_Candidate_Count'
                'Candidate_Reduction_Percent'
                'Mean_Search_Time_s'
                'Status'
                'Reason'
                });

            SearchEfficiencyTable = [SearchEfficiencyTable;T];

        end

        %% Execution status

        T = table( ...
            Dataset,Method, ...
            completed_folds(ds,m), ...
            num_runs*outer_Kfold, ...
            actual_elapsed(ds,m), ...
            projected_runtime(ds,m), ...
            status,reason, ...
            'VariableNames',{
            'Dataset'
            'Method'
            'Completed_Folds'
            'Required_Folds'
            'Actual_Elapsed_s'
            'Projected_Runtime_s'
            'Status'
            'Reason'
            });

        StatusTable = [StatusTable;T];

    end

end

%% ================================================================
% 14. Direct Method Comparisons
%% ================================================================

SpearmanKendallTable = table();

AdaptiveExhaustiveTable = table();

for ds = 1:num_datasets

    Dataset = string(datasets{ds,1});

    %% Spearman vs Kendall

    S = ID_ADAPTIVE_SPEARMAN;
    Kd = ID_ADAPTIVE_KENDALL;

    available = ...
        dataset_status(ds,S) == "Completed" && ...
        dataset_status(ds,Kd) == "Completed";

    if available

        speedup = MEAN(ds,Kd,12)/max(MEAN(ds,S,12),eps);

        comparison_status = "Available";

    else

        speedup = NaN;

        comparison_status = "Unavailable";

    end

    T = table( ...
        Dataset, ...
        MEAN(ds,S,1), ...
        MEAN(ds,Kd,1), ...
        MEAN(ds,S,1)-MEAN(ds,Kd,1), ...
        MEAN(ds,S,12), ...
        MEAN(ds,Kd,12), ...
        speedup, ...
        MEAN(ds,S,4), ...
        MEAN(ds,Kd,4), ...
        comparison_status, ...
        'VariableNames',{
        'Dataset'
        'Spearman_Accuracy'
        'Kendall_Accuracy'
        'Accuracy_Difference_pp'
        'Spearman_Total_Time_s'
        'Kendall_Total_Time_s'
        'Speedup_Kendall_over_Spearman'
        'Spearman_Selected_c'
        'Kendall_Selected_c'
        'Status'
        });

    SpearmanKendallTable = [SpearmanKendallTable;T];

    %% Adaptive vs Exhaustive Kendall

    A = ID_ADAPTIVE_KENDALL;
    E = ID_EXHAUSTIVE_KENDALL;

    available = ...
        dataset_status(ds,A) == "Completed" && ...
        dataset_status(ds,E) == "Completed";

    if available

        speedup = MEAN(ds,E,7)/max(MEAN(ds,A,7),eps);

        comparison_status = "Available";

    else

        speedup = NaN;

        comparison_status = "Unavailable";

    end

    T = table( ...
        Dataset, ...
        MEAN(ds,A,1), ...
        MEAN(ds,E,1), ...
        MEAN(ds,A,1)-MEAN(ds,E,1), ...
        MEAN(ds,A,4), ...
        MEAN(ds,E,4), ...
        MEAN(ds,A,6), ...
        MEAN(ds,E,6), ...
        MEAN(ds,A,7), ...
        MEAN(ds,E,7), ...
        speedup, ...
        comparison_status, ...
        'VariableNames',{
        'Dataset'
        'Adaptive_Accuracy'
        'Exhaustive_Accuracy'
        'Accuracy_Difference_pp'
        'Adaptive_Selected_c'
        'Exhaustive_Selected_c'
        'Adaptive_Candidates'
        'Exhaustive_Candidates'
        'Adaptive_Search_Time_s'
        'Exhaustive_Search_Time_s'
        'Search_Speedup'
        'Status'
        });

    AdaptiveExhaustiveTable = [AdaptiveExhaustiveTable;T];

end

%% ================================================================
% 15. Reproducibility Table
%% ================================================================

ReproducibilityTable = table( ...
    [
    "Number of runs"
    "Outer CV"
    "Inner CV"
    "Reliability CV"
    "Base seed"
    "First run seed"
    "Last run seed"
    "Reliability indicator"
    "Discriminability indicator"
    "MI bins"
    "Topology"
    "Linkage"
    "Coarse anchors"
    "Fine radius"
    "Threshold tolerance"
    "Maximum inner evaluation samples"
    "Search range"
    "Selection criterion"
    "Tie-breaking"
    "Runtime budget"
    "Runtime projection minimum folds"
    "Runtime projection minimum candidates"
    "Correlation block size"
    "Spearman implementation"
    "Timing convention"
    "Timeout mechanism"
    "Incomplete results"
    ], ...
    [
    string(num_runs)
    string(outer_Kfold)+"-fold"
    string(inner_Kfold)+"-fold"
    string(reliability_folds)+"-fold"
    string(base_seed)
    string(run_seeds(1))
    string(run_seeds(end))
    "OOF Balanced Accuracy"
    "Mutual Information"
    "10"
    "Absolute Spearman / Kendall"
    "Average"
    string(M_grid)
    string(fine_radius)
    string(threshold_tol)
    string(max_eval_samples)
    "1,...,d"
    "Mean inner-fold accuracy"
    "Prefer smaller c"
    string(T_max)+" s"
    string(min_folds_for_projection)
    string(min_candidates_for_projection)
    string(block_size)
    "Pearson correlation of tied ranks"
    "Total time includes common BPA preprocessing"
    "Cooperative checks and runtime projection"
    "Excluded from final performance statistics"
    ], ...
    'VariableNames',{'Setting','Value'});

%% ================================================================
% 16. Export Excel Results
%% ================================================================

if isfile(output_file)
    delete(output_file);
end

result_tables = {
    MainResultsTable,          'Main Results';
    RuntimeTable,              'Runtime';
    SearchEfficiencyTable,     'Search Efficiency';
    SpearmanKendallTable,      'Spearman vs Kendall';
    AdaptiveExhaustiveTable,   'Adaptive vs Exhaustive';
    StatusTable,               'Method Status';
    ReproducibilityTable,      'Reproducibility'
};

for i = 1:size(result_tables,1)

    writetable( ...
        result_tables{i,1},output_file, ...
        'Sheet',result_tables{i,2});

end

if ~isempty(RunResultsTable)

    writetable(RunResultsTable,output_file, ...
        'Sheet','Run Results');

end

%% ================================================================
% 17. Save Raw Results
%% ================================================================

save(raw_mat_file, ...
    'datasets','method_names','metric_names', ...
    'num_runs','outer_Kfold','inner_Kfold', ...
    'reliability_folds','base_seed','run_seeds', ...
    'inner_seed_offset','reliability_seed_offset', ...
    'opts','T_max','dataset_info', ...
    'MEAN','STD', ...
    'dataset_status','dataset_reason', ...
    'completed_folds','actual_elapsed','projected_runtime', ...
    'all_fold_results','all_run_results', ...
    'all_outer_fold_assignment', ...
    'all_search_records', ...
    'all_predictions','all_probabilities','all_labels', ...
    'MainResultsTable','RuntimeTable', ...
    'SearchEfficiencyTable','SpearmanKendallTable', ...
    'AdaptiveExhaustiveTable','StatusTable', ...
    'ReproducibilityTable','RunResultsTable', ...
    '-v7.3');

%% 18. Console Summary

fprintf('\n============================================================\n');
fprintf('EXPERIMENT 4: FINAL RESULTS\n');
fprintf('============================================================\n');

disp(MainResultsTable);

fprintf('\nRuntime and completion status:\n');

disp(StatusTable);

fprintf('\nExcel results:\n%s\n',output_file);

fprintf('\nRaw MATLAB results:\n%s\n',raw_mat_file);

fprintf('============================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Dataset Loading

function [X,y] = load_dataset(filename,K)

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
        'Missing or nonnumeric feature values.');

    y_cat = categorical(T{:,end});

    assert(~any(isundefined(y_cat)), ...
        'Missing class labels.');

    classes = categories(y_cat);

    assert(numel(classes) == K, ...
        'Configured and detected class counts differ.');

    y = zeros(N,1);

    for k = 1:K

        y(y_cat == classes{k}) = k;

    end

end


%% 2. Gaussian Parameters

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


%% ================================================================
% 3. Fit Shared Weighting and Topology Branches
%
% WeightedNoCluster supplies the final W4 feature weights.
% The same weights are reused for all candidate cluster counts.
%% ================================================================

function model = fit_base_model( ...
    X,y,means,stds,K,topology,seed,opts,timer)

    check_budget(timer,opts.T_max);

    %% Final W4 weighting

    weight_opts = struct( ...
        'reliability_folds',opts.reliability_folds, ...
        'reliability_seed',seed);

    W = WeightedNoCluster( ...
        'train',X,y,means,stds,K,'default',weight_opts);

    assert(strcmp(W.weight_mode,'W4'));

    assert(max(abs( ...
        W.alpha_f(:)-W.oof_balanced_accuracy(:))) ...
        <= 1e-12);

    check_budget(timer,opts.T_max);

    %% Hierarchical topology

    Z = build_topology_tree( ...
        X,topology,opts.block_size,timer,opts.T_max);

    model = struct( ...
        'Z',Z, ...
        'base_w',W.base_w(:), ...
        'K',K, ...
        'd',size(X,2), ...
        'topology',topology, ...
        'oof_assignment',W.oof_assignment, ...
        'reliability_seed',seed);

end


%% ================================================================
% 4. Blockwise Topology Construction
%
% Spearman:
%   Exact Pearson correlation of tied ranks.
%
% Kendall:
%   Exact MATLAB Kendall correlation.
%
% Both:
%   D(i,j) = 1-abs(R(i,j))
%   Average linkage
%
% Blockwise computation permits runtime-budget checks
% during correlation-matrix construction.
%% ================================================================

function Z = build_topology_tree( ...
    X,topology,block_size,timer,T_max)

    d = size(X,2);

    if d == 1

        Z = zeros(0,3);

        return;

    end

    %% Spearman rank transformation

    if strcmpi(topology,'Spearman')

        R = tiedrank(X);

        R = R-mean(R,1);

        column_norm = sqrt(sum(R.^2,1));

        column_norm(column_norm == 0) = 1;

        R = R./column_norm;

    elseif ~strcmpi(topology,'Kendall')

        error('Unsupported topology: %s',topology);

    end

    %% Store only the condensed distance vector.
    %
    % Ordering is consistent with MATLAB pdist/squareform:
    % (1,2),(1,3),...,(1,d),(2,3),...

    check_budget(timer,T_max);

    dist = zeros(1,d*(d-1)/2);

    %% Blockwise upper-triangular correlations

    for first_i = 1:block_size:d

        I = first_i:min(first_i+block_size-1,d);

        for first_j = first_i:block_size:d

            check_budget(timer,T_max);

            J = first_j:min(first_j+block_size-1,d);

            if strcmpi(topology,'Spearman')

                C = R(:,I).'*R(:,J);

            else

                C = corr(X(:,I),X(:,J), ...
                    'Type','Kendall', ...
                    'Rows','pairwise');

            end

            C(~isfinite(C)) = 0;

            C = max(-1,min(1,C));

            Dblock = 1-abs(C);

            %% Convert block entries to condensed indices

            for a = 1:numel(I)

                i = I(a);

                valid = J > i;

                j = J(valid);

                if isempty(j)
                    continue;
                end

                indices = ...
                    (i-1)*(2*d-i)/2+(j-i);

                dist(indices) = Dblock(a,valid);

            end

            check_budget(timer,T_max);

        end

    end

    %% Average-linkage hierarchy

    Z = linkage(dist,'average');

    check_budget(timer,T_max);

end


%% ================================================================
% 5. Nested Cluster-Count Selection
%
% All inner models are fitted independently.
% The same fitted weights, trees and validation BPAs
% are reused across candidate cluster counts.
%% ================================================================

function [best_c,record] = nested_search( ...
    X,y,K,PPT,topology,exhaustive,opts,timer)

    [N,d] = size(X);

    L = opts.inner_folds;

    assert(all(accumarray(y,1,[K,1]) >= L), ...
        'Insufficient samples for inner CV.');

    old_rng = rng;

    cleanup = onCleanup(@() rng(old_rng));

    rng(opts.inner_seed,'twister');

    cv = cvpartition(y,'KFold',L);

    inner_models = cell(L,1);

    record = struct();

    record.inner_seed = opts.inner_seed;

    record.reliability_seed = opts.reliability_seed;

    record.train_indices = cell(L,1);
    record.val_indices = cell(L,1);
    record.eval_indices = cell(L,1);
    record.oof_assignment = cell(L,1);

    frequency = zeros(N,1);

    coarse_candidates = [];

    %% Prepare independent inner-fold models

    for l = 1:L

        check_budget(timer,opts.T_max);

        tr = find(training(cv,l));
        va = find(test(cv,l));

        assert(isempty(intersect(tr,va)));

        assert(numel(union(tr,va)) == N);

        %% Validation subsampling

        rng(opts.inner_seed+1000+l,'twister');

        local_eval = stratified_subsample( ...
            y(va),opts.max_eval_samples);

        ev = va(local_eval);

        assert(all(ismember(ev,va)));

        assert(isempty(intersect(tr,ev)));

        %% Independent parameter estimation

        [mu,sigma] = estimate_gaussian( ...
            X(tr,:),y(tr),K);

        base = fit_base_model( ...
            X(tr,:),y(tr),mu,sigma,K, ...
            topology,opts.reliability_seed+l, ...
            opts,timer);

        CBPA = generate_bpas( ...
            X(ev,:),mu,sigma,K,timer,opts.T_max);

        inner_models{l} = struct( ...
            'base',base, ...
            'CBPA',{CBPA}, ...
            'y',y(ev));

        %% Save validation records

        record.train_indices{l} = tr;

        record.val_indices{l} = va;

        record.eval_indices{l} = ev;

        record.oof_assignment{l} = base.oof_assignment;

        frequency(va) = frequency(va)+1;

        %% Generate coarse candidates from current hierarchy

        if ~exhaustive

            c_l = coarse_from_tree( ...
                base.Z,d,opts.M_grid,opts.threshold_tol);

            coarse_candidates = [
                coarse_candidates
                c_l(:)
            ];

        end

    end

    assert(all(frequency == 1), ...
        'Incomplete nested validation partition.');

    %% ============================================================
    % Exhaustive Search
    %% ============================================================

    if exhaustive

        candidates = (1:d).';

        scores = evaluate_candidates( ...
            candidates,inner_models,K,PPT, ...
            opts,timer);

        record.coarse_candidates = [];
        record.fine_candidates = [];

    %% ============================================================
    % Coarse-to-Fine Search
    %% ============================================================

    else

        %% Coarse stage

        coarse_candidates = unique([
            1
            coarse_candidates
            d
        ]);

        coarse_scores = evaluate_candidates( ...
            coarse_candidates,inner_models,K,PPT, ...
            opts,timer);

        best_coarse = choose_best_c( ...
            coarse_candidates,coarse_scores);

        %% Fine stage

        fine_candidates = ...
            (max(1,best_coarse-opts.fine_radius): ...
             min(d,best_coarse+opts.fine_radius)).';

        fine_candidates = setdiff( ...
            fine_candidates,coarse_candidates);

        fine_scores = evaluate_candidates( ...
            fine_candidates,inner_models,K,PPT, ...
            opts,timer);

        candidates = [
            coarse_candidates
            fine_candidates
        ];

        scores = [
            coarse_scores
            fine_scores
        ];

        record.coarse_candidates = coarse_candidates;

        record.fine_candidates = fine_candidates;

    end

    %% Final selected cluster number

    best_c = choose_best_c(candidates,scores);

    record.candidates = candidates;

    record.scores = scores;

    record.selected_c = best_c;

    record.best_accuracy = ...
        scores(find(candidates == best_c,1));

    record.index_audit_passed = true;

end


%% 6. Coarse Candidates from Hierarchical Tree

function candidates = coarse_from_tree(Z,d,M,tol)

    if d == 1

        candidates = 1;

        return;

    end

    thresholds = linspace(0,Z(end,3),M);

    thresholds = max(thresholds,tol);

    candidates = zeros(M,1);

    for i = 1:M

        candidates(i) = d-sum(Z(:,3) <= thresholds(i));

    end

    candidates = unique([1;candidates;d]);

end


%% ================================================================
% 7. Candidate Evaluation with Runtime Safeguards
%
% Both search strategies use exactly the same evaluator.
%% ================================================================

function scores = evaluate_candidates( ...
    candidates,inner_models,K,PPT,opts,timer)

    n_candidates = numel(candidates);

    scores = zeros(n_candidates,1);

    candidate_times = zeros(n_candidates,1);

    L = numel(inner_models);

    for i = 1:n_candidates

        check_budget(timer,opts.T_max);

        t = tic;

        c = candidates(i);

        fold_acc = zeros(L,1);

        for l = 1:L

            check_budget(timer,opts.T_max);

            I = inner_models{l};

            model = build_fixed_model(I.base,c);

            pred = predict_model( ...
                I.CBPA,model,K,PPT,timer,opts.T_max);

            fold_acc(l) = mean(pred == I.y);

        end

        scores(i) = mean(fold_acc);

        candidate_times(i) = toc(t);

        %% Runtime projection for the remaining candidate batch.
        %
        % This is a heuristic projection, not a measured timeout.

        if i >= opts.min_candidates_for_projection && ...
                i < n_candidates

            remaining = n_candidates-i;

            projected_remaining = ...
                mean(candidate_times(1:i))*remaining;

            if toc(timer)+projected_remaining > opts.T_max

                error('AHCWEC:ProjectedRuntime', ...
                    ['Projected remaining candidate search ' ...
                     'exceeds runtime budget. Evaluated %d/%d ' ...
                     'candidates in current batch.'], ...
                    i,n_candidates);

            end

        end

    end

end


%% 8. Best Candidate Selection

function c = choose_best_c(candidates,scores)

    assert(~isempty(candidates));

    best = max(scores);

    tied = abs(scores-best) <= 1e-12;

    c = min(candidates(tied));

end


%% ================================================================
% 9. Build Fixed-c Compression Model
%
% Use sparse compression matrix:
%
%   B_cluster = W * CBPA
%
% W has dimensions c x d with only d nonzero entries.
%
% This avoids constructing a dense compression matrix
% and improves high-dimensional compression efficiency.
%% ================================================================

function model = build_fixed_model(base,c)

    d = base.d;

    assert(c >= 1 && c <= d && c == floor(c));

    cluster_id = cut_tree_exact(base.Z,d,c);

    w = base.base_w(:);

    %% Cluster-wise weight normalization

    cluster_sum = accumarray( ...
        cluster_id,w,[c,1]);

    cluster_size = accumarray( ...
        cluster_id,1,[c,1]);

    denominator = cluster_sum(cluster_id);

    valid = isfinite(denominator) & denominator > 1e-12;

    normalized_w = zeros(d,1);

    normalized_w(valid) = ...
        w(valid)./denominator(valid);

    normalized_w(~valid) = ...
        1./cluster_size(cluster_id(~valid));

    %% Sparse cluster compression matrix

    W = sparse( ...
        cluster_id,(1:d).',normalized_w,c,d);

    assert(all(abs(full(sum(W,2))-1) <= 1e-10));

    model = struct( ...
        'W',W, ...
        'c',c, ...
        'cluster_id',cluster_id);

end


%% ================================================================
% 10. Exact Hierarchical Tree Cutting
%% ================================================================

function id = cut_tree_exact(Z,d,c)

    if c == 1

        id = ones(d,1);

        return;

    elseif c == d

        id = (1:d).';

        return;

    end

    parent = 1:d;

    representative = zeros(2*d-1,1);

    representative(1:d) = (1:d).';

    %% Apply exactly d-c merges

    for t = 1:d-c

        ra = representative(Z(t,1));

        rb = representative(Z(t,2));

        while parent(ra) ~= ra

            parent(ra) = parent(parent(ra));

            ra = parent(ra);

        end

        while parent(rb) ~= rb

            parent(rb) = parent(parent(rb));

            rb = parent(rb);

        end

        parent(rb) = ra;

        representative(d+t) = ra;

    end

    %% Find final cluster roots

    roots = zeros(d,1);

    for i = 1:d

        r = i;

        while parent(r) ~= r

            parent(r) = parent(parent(r));

            r = parent(r);

        end

        roots(i) = r;

    end

    [~,~,id] = unique(roots,'stable');

    id = id(:);

    assert(numel(unique(id)) == c, ...
        'Incorrect number of clusters.');

end


%% ================================================================
% 11. BPA Generation
%
% Gaussian densities are vectorized across features.
% Gaussian_BPA remains unchanged.
%% ================================================================

function CBPA_set = generate_bpas( ...
    X,means,stds,K,timer,T_max)

    [N,d] = size(X);

    nF = 2^K-1;

    CBPA_set = cell(N,1);

    for i = 1:N

        check_budget(timer,T_max);

        %% Gaussian density matrix: K x d

        scores = normpdf( ...
            repmat(X(i,:),K,1),means,stds);

        s = sum(scores,1);

        valid = isfinite(s) & s > 1e-12;

        probs = ones(K,d)/K;

        probs(:,valid) = ...
            scores(:,valid)./s(valid);

        %% Feature-level BPA generation

        CBPA = zeros(d,nF);

        for f = 1:d

            if mod(f,128) == 0
                check_budget(timer,T_max);
            end

            m = Gaussian_BPA(K,probs(:,f).');

            assert(numel(m) == nF);

            CBPA(f,:) = normalize_bba(m);

        end

        CBPA_set{i} = CBPA;

    end

end


%% ================================================================
% 12. Prediction
%
% Empty model: Full D-S
% Otherwise  : Sparse weighted cluster compression
%% ================================================================

function [pred,prob] = predict_model( ...
    CBPA_set,model,K,PPT,timer,T_max)

    N = numel(CBPA_set);

    pred = zeros(N,1);

    prob = zeros(N,K);

    for i = 1:N

        check_budget(timer,T_max);

        CBPA = CBPA_set{i};

        if isempty(model)

            B = CBPA;

        else

            %% Sparse weighted soft compression

            B = model.W*CBPA;

            B = normalize_rows(B);

        end

        %% Intercluster Dempster fusion

        m = B(1,:);

        for q = 2:size(B,1)

            if mod(q,128) == 0
                check_budget(timer,T_max);
            end

            m = DS_matrix_combination(K,m,B(q,:));

        end

        m = normalize_bba(m);

        prob(i,:) = m*PPT;

        [~,pred(i)] = max(prob(i,:));

    end

    assert(all(isfinite(prob(:))));

    assert(all(abs(sum(prob,2)-1) <= 1e-8));

end


%% 13. Row-wise BPA Normalization

function B = normalize_rows(B)

    B = max(B,0);

    s = sum(B,2);

    valid = isfinite(s) & s >= 1e-12;

    B(valid,:) = B(valid,:)./s(valid);

    B(~valid,:) = 1/size(B,2);

end


%% 14. BPA Normalization

function m = normalize_bba(m)

    m = max(m(:).',0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12

        m = ones(size(m))/numel(m);

    else

        m = m/s;

    end

end


%% 15. Pignistic Probability Transformation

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


%% 16. Balanced Accuracy

function BA = balanced_accuracy(y,pred,K)

    recalls = nan(K,1);

    for k = 1:K

        idx = y == k;

        if any(idx)

            recalls(k) = mean(pred(idx) == k);

        end

    end

    BA = mean(recalls,'omitnan');

end


%% 17. Multiclass Brier Score

function score = brier_score(P,y,K)

    N = numel(y);

    Y = zeros(N,K);

    Y(sub2ind([N,K],(1:N).',y(:))) = 1;

    score = mean(sum((P-Y).^2,2));

end


%% 18. Stratified Validation Subsampling

function idx = stratified_subsample(y,max_samples)

    y = y(:);

    N = numel(y);

    if N <= max_samples

        idx = (1:N).';

        return;

    end

    classes = unique(y);

    K = numel(classes);

    counts = zeros(K,1);

    for k = 1:K

        counts(k) = sum(y == classes(k));

    end

    target = max_samples*counts/N;

    allocation = floor(target);

    minimum = zeros(K,1);

    if max_samples >= K

        minimum(:) = 1;

    end

    allocation = max(allocation,minimum);

    allocation = min(allocation,counts);

    while sum(allocation) < max_samples

        deficit = target-allocation;

        deficit(allocation >= counts) = -inf;

        [~,k] = max(deficit);

        allocation(k) = allocation(k)+1;

    end

    while sum(allocation) > max_samples

        excess = allocation-target;

        excess(allocation <= minimum) = -inf;

        [~,k] = max(excess);

        allocation(k) = allocation(k)-1;

    end

    idx = [];

    for k = 1:K

        current = find(y == classes(k));

        selected = current( ...
            randperm(numel(current),allocation(k)));

        idx = [idx;selected(:)];

    end

    idx = sort(idx);

    assert(numel(idx) == max_samples);

end


%% 19. Runtime Budget Check

function check_budget(timer,T_max)

    elapsed = toc(timer);

    if elapsed >= T_max

        error('AHCWEC:BudgetExceeded', ...
            'Actual elapsed time %.2f s exceeds budget %.2f s.', ...
            elapsed,T_max);

    end

end


%% 20. Format Mean +/- Standard Deviation

function s = format_metric(mu,sd,status,suffix)

    if status ~= "Completed"

        s = "SKIPPED";

    elseif ~isfinite(mu)

        s = "N/A";

    else

        if strcmp(suffix,'%%')

            s = string(sprintf( ...
                '%.2f%% +/- %.2f%%',mu,sd));

        else

            s = string(sprintf( ...
                '%.2f +/- %.2f',mu,sd));

        end

    end

end