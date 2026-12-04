%% ================================================================
% Experiment 1: Updated Comprehensive Ablation Study
%
% All AH-CWEC variants use:
%   Reliability      : OOF Balanced Accuracy
%   Cluster selection: Nested Cross-Validation
%   Linkage          : Average
%
% Methods:
%   1. Full D-S
%   2. Pearson  + Fisher
%   3. Spearman + Fisher
%   4. Pearson  + MI
%   5. Spearman + MI
%   6. Kendall  + Fisher
%   7. Kendall  + MI (Final AH-CWEC)
%
% Outer CV       : 5-fold x 50 runs
% Inner CV       : 3-fold
% Reliability CV : 3-fold
%
% All outputs are saved to the parent directory.
%% ================================================================

clc;
clear;
close all;

%% 1. Experimental Configuration

num_runs = 20;
Kfold = 5;

base_seed = 2026;

mode = 'default';
sim_mode = 'exact';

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
%
% No predefined c_max is used.
% Each method independently selects c by nested CV.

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

%% 3. Method Configuration

method_names = {
    'Full D-S'
    'Pearson + Fisher'
    'Spearman + Fisher'
    'Pearson + MI'
    'Spearman + MI'
    'Kendall + Fisher'
    'Kendall + MI'
};

method_tags = {
    'FullDS'
    'Pearson_Fisher'
    'Spearman_Fisher'
    'Pearson_MI'
    'Spearman_MI'
    'Kendall_Fisher'
    'Kendall_MI'
};

topology_modes = {
    'none'
    'Pearson'
    'Spearman'
    'Pearson'
    'Spearman'
    'Kendall'
    'Kendall'
};

weight_modes = {
    'none'
    'W2'
    'W2'
    'W4'
    'W4'
    'W2'
    'W4'
};

num_methods = numel(method_names);

%% 4. Paths and Dependencies

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)

    code_dir = pwd;

end

parent_dir = fileparts(code_dir);

data_dir = code_dir;

addpath(code_dir);

required_functions = {
    'ClusterCompress_Nested_Ablation'
    'ClusterCompress_Nested_Weight'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required_functions)

    assert(exist(required_functions{i}, 'file') ~= 0, ...
        'Missing dependency: %s.m', ...
        required_functions{i});

end

output_file = fullfile(parent_dir, ...
    'Experiment1_Ablation_Nested_OOF.xlsx');

raw_mat_file = fullfile(parent_dir, ...
    'Experiment1_Ablation_Nested_OOF.mat');

accuracy_pdf = fullfile(parent_dir, ...
    'Experiment1_Ablation_Accuracy.pdf');

brier_pdf = fullfile(parent_dir, ...
    'Experiment1_Ablation_Brier.pdf');

rank_pdf = fullfile(parent_dir, ...
    'Experiment1_Ablation_Ranks.pdf');

compression_pdf = fullfile(parent_dir, ...
    'Experiment1_Ablation_Compression.pdf');

fprintf('============================================================\n');
fprintf('Experiment 1: Updated Comprehensive Ablation Study\n');
fprintf('============================================================\n');
fprintf('Datasets       : %d\n', num_datasets);
fprintf('Methods        : %d\n', num_methods);
fprintf('Outer CV       : %d-fold x %d runs\n', Kfold, num_runs);
fprintf('Inner CV       : %d-fold\n', inner_opts.inner_folds);
fprintf('Reliability CV : %d-fold\n', inner_opts.reliability_folds);
fprintf('Reliability    : OOF Balanced Accuracy\n');
fprintf('Base seed      : %d\n', base_seed);
fprintf('Output path    : %s\n', parent_dir);
fprintf('============================================================\n');

%% 5. Result Containers
%
% Dimensions:
% Dataset x Method x Run x Outer fold

dims = [
    num_datasets, ...
    num_methods, ...
    num_runs, ...
    Kfold
];

ACC = nan(dims);
BRIER = nan(dims);

TIME = nan(dims);

SELECTED_C = nan(dims);

COMPRESSION = nan(dims);

INNER_ACC = nan(dims);

SELECTION_TIME = nan(dims);
REFIT_TIME = nan(dims);
WEIGHT_TIME = nan(dims);

WEIGHT_ENTROPY = nan(dims);
EFFECTIVE_FEATURES = nan(dims);

AUDIT_PASS = false(dims);

%% Run-level metrics

RUN_ACC = nan(num_datasets, num_methods, num_runs);

RUN_BA = nan(num_datasets, num_methods, num_runs);

RUN_F1 = nan(num_datasets, num_methods, num_runs);

RUN_BRIER = nan(num_datasets, num_methods, num_runs);

RUN_TIME = nan(num_datasets, num_methods, num_runs);

%% Dataset information

dataset_info = zeros(num_datasets, 3);

%% Raw records

all_run_results = cell(num_datasets, 1);

all_fold_assignment = cell(num_datasets, 1);

all_predictions = cell(num_datasets, 1);
all_probabilities = cell(num_datasets, 1);

all_labels = cell(num_datasets, 1);
all_class_names = cell(num_datasets, 1);

all_feature_weights = cell(num_datasets, 1);

all_validation = cell(dims);

all_cluster_ids = cell(dims);

all_outer_train = cell(num_datasets, num_runs, Kfold);

all_outer_test = cell(num_datasets, num_runs, Kfold);

%% ================================================================
% 6. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    dataset_name = datasets{ds, 1};

    data_file = fullfile(data_dir, datasets{ds, 2});

    K = datasets{ds, 3};

    %% 6.1 Read dataset

    [X, y, classes] = load_dataset(data_file, K);

    [N, d] = size(X);

    dataset_info(ds, :) = [N, d, K];

    all_labels{ds} = y;
    all_class_names{ds} = classes;

    class_counts = accumarray(y, 1, [K, 1]);

    assert(all(class_counts >= Kfold), ...
        'Insufficient samples for stratified outer CV.');

    fprintf('\n############################################################\n');

    fprintf('Dataset %d/%d: %s\n', ...
        ds, num_datasets, dataset_name);

    fprintf('Samples=%d | Features=%d | Classes=%d\n', ...
        N, d, K);

    fprintf('############################################################\n');

    %% 6.2 Dataset-level containers

    Predictions = zeros(N, num_runs, num_methods);

    Probabilities = zeros(N, K, num_runs, num_methods);

    FoldAssignment = zeros(N, num_runs);

    FeatureWeights = nan( ...
        num_runs, Kfold, num_methods, d);

    PPT = build_ppt(K);

    %% ============================================================
    % 7. Repeated Outer Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        rng(run_seeds(run), 'twister');

        cv = cvpartition(y, 'KFold', Kfold);

        for fold = 1:Kfold

            %% 7.1 Shared outer training/test split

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

            all_outer_train{ds,run,fold} = ...
                outer_train;

            all_outer_test{ds,run,fold} = ...
                outer_test;

            FoldAssignment(te,run) = fold;

            %% 7.2 Shared deterministic seeds
            %
            % Identical to Experiment B.2.

            fold_opts = inner_opts;

            fold_opts.inner_seed = ...
                base_seed+inner_seed_offset+ ...
                (run-1)*Kfold+fold;

            fold_opts.reliability_seed = ...
                fold_opts.inner_seed+ ...
                reliability_seed_offset;

            %% 7.3 Shared Gaussian fitting and BPA generation

            t_common = tic;

            [means,stds] = estimate_gaussian( ...
                X_train,y_train,K);

            CBPA_test = generate_bpas( ...
                X_test,means,stds,K);

            common_time = toc(t_common);

            Y_true = zeros(n_test,K);

            Y_true(sub2ind([n_test,K], ...
                (1:n_test).',y_test)) = 1;

            %% Reference records for shared-fold audits

            reference_model = [];

            reference_fisher = [];

            reference_mi = [];

            %% ====================================================
            % 8. Evaluate Seven Methods
            %% ====================================================

            for m = 1:num_methods

                try

                    %% 8.1 Model training

                    t_train = tic;

                    if m == 1

                        % Full D-S baseline requires no clustering.

                        model = [];

                    else

                        fold_opts.weight_mode = ...
                            weight_modes{m};

                        fold_opts.topology_mode = ...
                            topology_modes{m};

                        model = ...
                            ClusterCompress_Nested_Ablation( ...
                            'train', ...
                            X_train,y_train, ...
                            means,stds,K, ...
                            mode,'auto',sim_mode,fold_opts);

                    end

                    train_time = toc(t_train);

                    %% 8.2 Audit experimental consistency

                    if m > 1

                        assert(model.c == model.selected_c, ...
                            'Selected cluster count mismatch.');

                        assert(strcmpi( ...
                            model.correlation_type, ...
                            topology_modes{m}), ...
                            'Unexpected topology mode.');

                        assert(strcmp( ...
                            model.weight_mode, ...
                            weight_modes{m}), ...
                            'Unexpected weighting mode.');

                        assert(isequaln(model.means,means), ...
                            'Gaussian means differ.');

                        assert(isequaln(model.stds,stds), ...
                            'Gaussian stds differ.');

                        v = audit_validation( ...
                            model,y_train, ...
                            outer_train,outer_test,fold_opts);

                        %% Verify identical CV partitions and OOF BA

                        if isempty(reference_model)

                            reference_model = model;

                        else

                            check_shared_protocol( ...
                                reference_model,model);

                        end

                        %% Verify identical weights within the same
                        % discriminability configuration.
                        %
                        % Pearson/Spearman/Kendall + Fisher must
                        % have identical base feature weights.
                        %
                        % Pearson/Spearman/Kendall + MI must
                        % have identical base feature weights.

                        if strcmp(weight_modes{m},'W2')

                            if isempty(reference_fisher)

                                reference_fisher = model;

                            else

                                check_shared_weights( ...
                                    reference_fisher,model);

                            end

                        elseif strcmp(weight_modes{m},'W4')

                            if isempty(reference_mi)

                                reference_mi = model;

                            else

                                check_shared_weights( ...
                                    reference_mi,model);

                            end

                        end

                        %% Verify Kendall configurations against
                        % the previously implemented W2/W4 function.
                        %
                        % Run the check on the first fold of each
                        % dataset; excluded from recorded runtime.

                        if run == 1 && fold == 1 && ...
                                ismember(m,[6,7])

                            check_reference_implementation( ...
                                model, ...
                                X_train,y_train,means,stds,K, ...
                                mode,sim_mode,fold_opts, ...
                                CBPA_test{1});

                            fprintf( ...
                                '    %s consistency check: PASS\n', ...
                                method_names{m});

                        end

                        all_validation{ds,m,run,fold} = v;

                        all_cluster_ids{ds,m,run,fold} = ...
                            model.cluster_id;

                    end

                    AUDIT_PASS(ds,m,run,fold) = true;

                    %% 8.3 Outer-test evaluation

                    t_test = tic;

                    pred = zeros(n_test,1);

                    prob = zeros(n_test,K);

                    for j = 1:n_test

                        CBPA = CBPA_test{j};

                        if m == 1

                            B_cluster = CBPA;

                        else

                            B_cluster = ...
                                ClusterCompress_Nested_Ablation( ...
                                'compress',CBPA,model);

                        end

                        [pred(j),prob(j,:)] = ...
                            fuse_and_predict(B_cluster,K,PPT);

                    end

                    test_time = toc(t_test);

                    assert(all(pred >= 1 & pred <= K), ...
                        'Invalid predicted labels.');

                    assert(all(isfinite(prob(:))), ...
                        'Invalid predicted probabilities.');

                    assert(all(abs(sum(prob,2)-1) < 1e-8), ...
                        'Invalid probability normalization.');

                    %% 8.4 Classification metrics

                    ACC(ds,m,run,fold) = ...
                        mean(pred == y_test);

                    BRIER(ds,m,run,fold) = ...
                        mean(sum((prob-Y_true).^2,2));

                    TIME(ds,m,run,fold) = ...
                        common_time+train_time+test_time;

                    Predictions(te,run,m) = pred;

                    Probabilities(te,:,run,m) = prob;

                    %% 8.5 Compression metrics

                    if m == 1

                        SELECTED_C(ds,m,run,fold) = d;

                        COMPRESSION(ds,m,run,fold) = 0;

                        SELECTION_TIME(ds,m,run,fold) = 0;

                        REFIT_TIME(ds,m,run,fold) = 0;

                        WEIGHT_TIME(ds,m,run,fold) = 0;

                        all_cluster_ids{ds,m,run,fold} = ...
                            (1:d).';

                    else

                        SELECTED_C(ds,m,run,fold) = ...
                            model.c;

                        COMPRESSION(ds,m,run,fold) = ...
                            1-model.c/d;

                        INNER_ACC(ds,m,run,fold) = ...
                            model.inner_val_accuracy;

                        SELECTION_TIME(ds,m,run,fold) = ...
                            model.selection_time;

                        REFIT_TIME(ds,m,run,fold) = ...
                            model.refit_time;

                        %% Weight diagnostics

                        info = model.weight_diagnostics;

                        FeatureWeights(run,fold,m,:) = ...
                            reshape( ...
                            info.normalized_weights,1,1,1,d);

                        WEIGHT_ENTROPY(ds,m,run,fold) = ...
                            info.weight_entropy;

                        EFFECTIVE_FEATURES(ds,m,run,fold) = ...
                            info.effective_features;

                        weight_time = info.weight_time;

                        for l = 1:numel( ...
                                v.inner_weight_diagnostics)

                            weight_time = weight_time+ ...
                                v.inner_weight_diagnostics{l}. ...
                                weight_time;

                        end

                        WEIGHT_TIME(ds,m,run,fold) = ...
                            weight_time;

                    end

                catch ME

                    fprintf('\n[EXPERIMENT ERROR]\n');

                    fprintf('Dataset : %s\n',dataset_name);

                    fprintf('Method  : %s\n',method_names{m});

                    fprintf('Run     : %d\n',run);

                    fprintf('Fold    : %d\n',fold);

                    fprintf('Reason  : %s\n',ME.message);

                    rethrow(ME);

                end

            end

        end

        %% ========================================================
        % 9. Run-Level Performance
        %% ========================================================

        for m = 1:num_methods

            %% Preserve original fold-mean accuracy convention.

            RUN_ACC(ds,m,run) = ...
                mean(reshape(ACC(ds,m,run,:),[],1));

            RUN_BRIER(ds,m,run) = ...
                mean(reshape(BRIER(ds,m,run,:),[],1));

            RUN_TIME(ds,m,run) = ...
                mean(reshape(TIME(ds,m,run,:),[],1));

            %% Balanced Accuracy and Macro-F1 from complete
            % out-of-fold predictions.

            pred = Predictions(:,run,m);

            assert(all(pred >= 1 & pred <= K), ...
                'Incomplete OOF predictions.');

            C = confusionmat(y,pred,'Order',1:K);

            [ba,f1] = classification_metrics(C);

            RUN_BA(ds,m,run) = ba;

            RUN_F1(ds,m,run) = f1;

        end

        %% Print run-level results

        fprintf('[%s] Run %02d/%02d | ', ...
            dataset_name,run,num_runs);

        for m = 1:num_methods

            fprintf('M%d=%.2f%%', ...
                m,100*RUN_ACC(ds,m,run));

            if m < num_methods

                fprintf(' | ');

            end

        end

        fprintf('\n');

    end

    %% 10. Store raw dataset results

    assert(all(FoldAssignment(:) >= 1), ...
        'Incomplete fold assignments.');

    all_predictions{ds} = Predictions;

    all_probabilities{ds} = Probabilities;

    all_fold_assignment{ds} = FoldAssignment;

    all_feature_weights{ds} = FeatureWeights;

    all_run_results{ds} = ...
        reshape(RUN_ACC(ds,:,:), ...
        num_methods,num_runs).';

    %% Dataset-level summary

    fprintf('\n============================================================\n');

    fprintf('%s: Final Results\n',dataset_name);

    fprintf('============================================================\n');

    for m = 1:num_methods

        acc = reshape(RUN_ACC(ds,m,:),[],1)*100;

        brier = reshape(RUN_BRIER(ds,m,:),[],1);

        c = reshape(SELECTED_C(ds,m,:,:),[],1);

        fprintf( ...
            ['%-22s | ACC=%.2f +/- %.2f%% | ' ...
             'Brier=%.5f | c*=%.2f\n'], ...
            method_names{m}, ...
            mean(acc),std(acc), ...
            mean(brier),mean(c));

    end

end

%% ================================================================
% 11. Aggregate Experimental Results
%% ================================================================

assert(all(AUDIT_PASS(:)), ...
    'One or more partition audits failed.');

assert(all(isfinite(ACC(:))), ...
    'Incomplete accuracy records.');

assert(all(isfinite(BRIER(:))), ...
    'Incomplete Brier records.');

Mean_ACC = mean(RUN_ACC,3)*100;

Std_ACC = std(RUN_ACC,0,3)*100;

Mean_BA = mean(RUN_BA,3)*100;

Std_BA = std(RUN_BA,0,3)*100;

Mean_F1 = mean(RUN_F1,3)*100;

Std_F1 = std(RUN_F1,0,3)*100;

Mean_Brier = mean(RUN_BRIER,3);

Std_Brier = std(RUN_BRIER,0,3);

Mean_Time = mean(RUN_TIME,3)*1000;

Std_Time = std(RUN_TIME,0,3)*1000;

Mean_C = aggregate_folds(SELECTED_C);

Std_C = aggregate_fold_std(SELECTED_C);

Mean_Compression = ...
    aggregate_folds(COMPRESSION)*100;

Mean_Inner_ACC = ...
    aggregate_folds(INNER_ACC)*100;

Mean_Selection_Time = ...
    aggregate_folds(SELECTION_TIME)*1000;

Mean_Refit_Time = ...
    aggregate_folds(REFIT_TIME)*1000;

Mean_Weight_Time = ...
    aggregate_folds(WEIGHT_TIME)*1000;

Mean_Weight_Entropy = ...
    aggregate_folds(WEIGHT_ENTROPY);

Mean_Effective_Features = ...
    aggregate_folds(EFFECTIVE_FEATURES);

%% ================================================================
% 12. Average Ranks
%% ================================================================

Ranks_ACC = zeros(num_datasets,num_methods);

Ranks_Brier = zeros(num_datasets,num_methods);

for ds = 1:num_datasets

    Ranks_ACC(ds,:) = ...
        tiedrank(-Mean_ACC(ds,:));

    Ranks_Brier(ds,:) = ...
        tiedrank(Mean_Brier(ds,:));

end

Average_Rank_ACC = mean(Ranks_ACC,1);

Average_Rank_Brier = mean(Ranks_Brier,1);

%% ================================================================
% 13. Statistical Tests
%
% Each dataset is treated as one statistical block.
%% ================================================================

if num_datasets >= 2

    [p_acc,Q_acc,F_acc,p_ID_acc] = ...
        friedman_analysis(Mean_ACC);

    [p_brier,Q_brier,F_brier,p_ID_brier] = ...
        friedman_analysis(Mean_Brier);

else

    p_acc = NaN;
    Q_acc = NaN;
    F_acc = NaN;
    p_ID_acc = NaN;

    p_brier = NaN;
    Q_brier = NaN;
    F_brier = NaN;
    p_ID_brier = NaN;

end

GlobalTests = table( ...
    ["Accuracy";"Brier Score"], ...
    [Q_acc;Q_brier], ...
    [p_acc;p_brier], ...
    [F_acc;F_brier], ...
    [p_ID_acc;p_ID_brier], ...
    'VariableNames',{
    'Metric'
    'Friedman_ChiSquare'
    'Friedman_p'
    'Iman_Davenport_F'
    'Iman_Davenport_p'
    });

%% 13.1 Comparisons against final AH-CWEC

final_method = 7;

final_pairs = [
    (1:6).', ...
    repmat(final_method,6,1)
];

Final_ACC_Tests = pairwise_analysis( ...
    Mean_ACC,final_pairs,method_names,true);

Final_Brier_Tests = pairwise_analysis( ...
    Mean_Brier,final_pairs,method_names,false);

%% 13.2 Planned indicator comparisons
%
% Discriminability branch:
%   Pearson  + Fisher vs Pearson  + MI
%   Spearman + Fisher vs Spearman + MI
%   Kendall  + Fisher vs Kendall  + MI
%
% Topology branch:
%   Pearson  vs Kendall, with Fisher fixed
%   Spearman vs Kendall, with Fisher fixed
%   Pearson  vs Kendall, with MI fixed
%   Spearman vs Kendall, with MI fixed

planned_pairs = [
    2,4;
    3,5;
    6,7;
    2,6;
    3,6;
    4,7;
    5,7
];

comparison_types = [
    "Discriminability";
    "Discriminability";
    "Discriminability";
    "Topology";
    "Topology";
    "Topology";
    "Topology"
];

Planned_ACC_Tests = pairwise_analysis( ...
    Mean_ACC,planned_pairs,method_names,true);

Planned_Brier_Tests = pairwise_analysis( ...
    Mean_Brier,planned_pairs,method_names,false);

Planned_ACC_Tests = addvars( ...
    Planned_ACC_Tests,comparison_types, ...
    'Before',1, ...
    'NewVariableNames','ComparisonType');

Planned_Brier_Tests = addvars( ...
    Planned_Brier_Tests,comparison_types, ...
    'Before',1, ...
    'NewVariableNames','ComparisonType');

%% ================================================================
% 14. Result Tables
%% ================================================================

dataset_names = string(datasets(:,1));

dataset_columns = matlab.lang.makeValidName( ...
    cellstr(dataset_names));

dataset_columns = matlab.lang.makeUniqueStrings( ...
    dataset_columns);

%% 14.1 Paper-ready Accuracy Table

result_string = strings(num_methods,num_datasets);

for m = 1:num_methods

    for ds = 1:num_datasets

        result_string(m,ds) = sprintf( ...
            '%.2f +/- %.2f', ...
            Mean_ACC(ds,m),Std_ACC(ds,m));

    end

end

ResultTable = array2table( ...
    result_string, ...
    'VariableNames',dataset_columns);

ResultTable = addvars( ...
    ResultTable,string(method_names), ...
    'Before',1, ...
    'NewVariableNames','Method');

ResultTable.Mean_Accuracy = ...
    mean(Mean_ACC,1).';

ResultTable.Average_Rank = ...
    Average_Rank_ACC.';

%% 14.2 Numerical performance tables

MeanAccuracyTable = make_method_table( ...
    Mean_ACC,method_names,dataset_columns);

StdAccuracyTable = make_method_table( ...
    Std_ACC,method_names,dataset_columns);

BalancedAccuracyTable = make_method_table( ...
    Mean_BA,method_names,dataset_columns);

BalancedAccuracyStdTable = make_method_table( ...
    Std_BA,method_names,dataset_columns);

MacroF1Table = make_method_table( ...
    Mean_F1,method_names,dataset_columns);

MacroF1StdTable = make_method_table( ...
    Std_F1,method_names,dataset_columns);

BrierTable = make_method_table( ...
    Mean_Brier,method_names,dataset_columns);

BrierStdTable = make_method_table( ...
    Std_Brier,method_names,dataset_columns);

%% 14.3 Compression and runtime tables

ClusterTable = make_method_table( ...
    Mean_C,method_names,dataset_columns);

ClusterStdTable = make_method_table( ...
    Std_C,method_names,dataset_columns);

CompressionTable = make_method_table( ...
    Mean_Compression,method_names,dataset_columns);

RuntimeTable = make_method_table( ...
    Mean_Time,method_names,dataset_columns);

RuntimeStdTable = make_method_table( ...
    Std_Time,method_names,dataset_columns);

SelectionTimeTable = make_method_table( ...
    Mean_Selection_Time,method_names,dataset_columns);

RefitTimeTable = make_method_table( ...
    Mean_Refit_Time,method_names,dataset_columns);

WeightTimeTable = make_method_table( ...
    Mean_Weight_Time,method_names,dataset_columns);

EntropyTable = make_method_table( ...
    Mean_Weight_Entropy,method_names,dataset_columns);

EffectiveFeatureTable = make_method_table( ...
    Mean_Effective_Features,method_names,dataset_columns);

InnerAccuracyTable = make_method_table( ...
    Mean_Inner_ACC,method_names,dataset_columns);

%% 14.4 Rank tables

AccuracyRankTable = make_method_table( ...
    Ranks_ACC,method_names,dataset_columns);

BrierRankTable = make_method_table( ...
    Ranks_Brier,method_names,dataset_columns);

%% 14.5 Overall summary

OverallSummary = table( ...
    string(method_names), ...
    mean(Mean_ACC,1).', ...
    mean(Std_ACC,1).', ...
    mean(Mean_BA,1).', ...
    mean(Mean_F1,1).', ...
    mean(Mean_Brier,1).', ...
    Average_Rank_ACC.', ...
    Average_Rank_Brier.', ...
    mean(Mean_C,1).', ...
    mean(Mean_Compression,1).', ...
    mean(Mean_Time,1).', ...
    mean(Mean_Weight_Time,1).', ...
    'VariableNames',{
    'Method'
    'Mean_Accuracy'
    'Mean_Accuracy_SD'
    'Balanced_Accuracy'
    'Macro_F1'
    'Brier_Score'
    'Accuracy_Rank'
    'Brier_Rank'
    'Mean_Selected_c'
    'Compression_Percent'
    'Runtime_ms'
    'Weight_Time_ms'
    });

%% 14.6 Factor-wise descriptive comparison
%
% Average across the corresponding configurations.
% These averages are descriptive, not independent observations.

factor_names = [
    "Pearson"
    "Spearman"
    "Kendall"
    "Fisher"
    "MI"
];

factor_indices = {
    [2,4]
    [3,5]
    [6,7]
    [2,3,6]
    [4,5,7]
};

Factor_ACC = zeros(5,1);

Factor_Brier = zeros(5,1);

Factor_Compression = zeros(5,1);

Factor_Runtime = zeros(5,1);

for i = 1:5

    idx = factor_indices{i};

    Factor_ACC(i) = mean( ...
        Mean_ACC(:,idx),'all');

    Factor_Brier(i) = mean( ...
        Mean_Brier(:,idx),'all');

    Factor_Compression(i) = mean( ...
        Mean_Compression(:,idx),'all');

    Factor_Runtime(i) = mean( ...
        Mean_Time(:,idx),'all');

end

FactorSummary = table( ...
    factor_names, ...
    Factor_ACC,Factor_Brier, ...
    Factor_Compression,Factor_Runtime, ...
    'VariableNames',{
    'Indicator'
    'Mean_Accuracy'
    'Mean_Brier'
    'Mean_Compression'
    'Runtime_ms'
    });

%% 14.7 Results excluding Soybean
%
% Sensitivity analysis only.
% The full ten-dataset results remain the primary results.

idx_without_soybean = ...
    ~strcmpi(datasets(:,1),'Soybean');

if any(idx_without_soybean)

    A_without = Mean_ACC(idx_without_soybean,:);

    B_without = Mean_Brier(idx_without_soybean,:);

    R_without = zeros(size(A_without));

    RB_without = zeros(size(B_without));

    for i = 1:size(A_without,1)

        R_without(i,:) = tiedrank(-A_without(i,:));

        RB_without(i,:) = tiedrank(B_without(i,:));

    end

    WithoutSoybean = table( ...
        string(method_names), ...
        mean(A_without,1).', ...
        mean(B_without,1).', ...
        mean(R_without,1).', ...
        mean(RB_without,1).', ...
        mean(Mean_BA(idx_without_soybean,:),1).', ...
        mean(Mean_Compression( ...
            idx_without_soybean,:),1).', ...
        'VariableNames',{
        'Method'
        'Accuracy'
        'Brier'
        'Accuracy_Rank'
        'Brier_Rank'
        'Balanced_Accuracy'
        'Compression'
        });

else

    WithoutSoybean = table();

end

%% 14.8 Dataset information

DatasetConfigTable = table( ...
    dataset_names, ...
    string(datasets(:,2)), ...
    dataset_info(:,1), ...
    dataset_info(:,2), ...
    dataset_info(:,3), ...
    repmat("Nested",num_datasets,1), ...
    'VariableNames',{
    'Dataset'
    'File'
    'Samples'
    'Features'
    'Classes'
    'Cluster_Selection'
    });

%% ================================================================
% 15. Validation Audit Table
%% ================================================================

num_records = prod(dims);

AuditDataset = strings(num_records,1);

AuditMethod = strings(num_records,1);

AuditRun = zeros(num_records,1);
AuditFold = zeros(num_records,1);

AuditOuterSeed = zeros(num_records,1);
AuditInnerSeed = nan(num_records,1);
AuditReliabilitySeed = nan(num_records,1);

AuditTrainSize = zeros(num_records,1);
AuditTestSize = zeros(num_records,1);

AuditNestedUsed = false(num_records,1);

AuditPassed = false(num_records,1);

AuditSelectedC = zeros(num_records,1);

AuditInnerAccuracy = nan(num_records,1);

AuditAccuracy = nan(num_records,1);

AuditBrier = nan(num_records,1);

AuditRuntime = nan(num_records,1);

row = 0;

for ds = 1:num_datasets

    for m = 1:num_methods

        for run = 1:num_runs

            for fold = 1:Kfold

                row = row+1;

                AuditDataset(row) = dataset_names(ds);

                AuditMethod(row) = method_names{m};

                AuditRun(row) = run;
                AuditFold(row) = fold;

                AuditOuterSeed(row) = run_seeds(run);

                AuditTrainSize(row) = numel( ...
                    all_outer_train{ds,run,fold});

                AuditTestSize(row) = numel( ...
                    all_outer_test{ds,run,fold});

                AuditPassed(row) = ...
                    AUDIT_PASS(ds,m,run,fold);

                AuditSelectedC(row) = ...
                    SELECTED_C(ds,m,run,fold);

                AuditInnerAccuracy(row) = ...
                    INNER_ACC(ds,m,run,fold)*100;

                AuditAccuracy(row) = ...
                    ACC(ds,m,run,fold)*100;

                AuditBrier(row) = ...
                    BRIER(ds,m,run,fold);

                AuditRuntime(row) = ...
                    TIME(ds,m,run,fold)*1000;

                if m > 1

                    v = all_validation{ds,m,run,fold};

                    AuditNestedUsed(row) = v.used;

                    AuditInnerSeed(row) = v.inner_seed;

                    AuditReliabilitySeed(row) = ...
                        v.inner_seed+reliability_seed_offset;

                end

            end

        end

    end

end

ValidationAudit = table( ...
    AuditDataset,AuditMethod, ...
    AuditRun,AuditFold, ...
    AuditOuterSeed,AuditInnerSeed,AuditReliabilitySeed, ...
    AuditTrainSize,AuditTestSize, ...
    AuditNestedUsed,AuditPassed, ...
    AuditSelectedC,AuditInnerAccuracy, ...
    AuditAccuracy,AuditBrier,AuditRuntime, ...
    'VariableNames',{
    'Dataset'
    'Method'
    'Run'
    'Fold'
    'Outer_Seed'
    'Inner_Seed'
    'Reliability_Seed'
    'Outer_Train_Size'
    'Outer_Test_Size'
    'Nested_Used'
    'Index_Audit_Passed'
    'Selected_c'
    'Inner_Accuracy'
    'Test_Accuracy'
    'Brier'
    'Runtime_ms'
    });

%% ================================================================
% 16. Reproducibility Settings
%% ================================================================

ReproducibilityTable = table( ...
    [
    "Number of datasets"
    "Number of methods"
    "Number of runs"
    "Outer folds"
    "Inner folds"
    "Reliability folds"
    "Base seed"
    "First run seed"
    "Last run seed"
    "Inner seed offset"
    "Reliability seed offset"
    "RNG generator"
    "Reliability indicator"
    "Discriminability indicators"
    "Topology indicators"
    "Linkage"
    "Cluster selection"
    "Coarse search anchors"
    "Fine search radius"
    "Max evaluation samples"
    "BPA generation"
    "Decision rule"
    "MI bins"
    "Algorithm path"
    ], ...
    [
    string(num_datasets)
    string(num_methods)
    string(num_runs)
    string(Kfold)
    string(inner_opts.inner_folds)
    string(inner_opts.reliability_folds)
    string(base_seed)
    string(run_seeds(1))
    string(run_seeds(end))
    string(inner_seed_offset)
    string(reliability_seed_offset)
    "twister"
    "OOF Balanced Accuracy"
    "Fisher / MI"
    "Pearson / Spearman / Kendall"
    "Average"
    "Nested Cross-Validation"
    string(inner_opts.num_coarse_steps)
    string(inner_opts.fine_radius)
    string(inner_opts.max_eval_samples)
    "Gaussian_BPA"
    "Pignistic Probability"
    "10"
    string(which('ClusterCompress_Nested_Ablation'))
    ], ...
    'VariableNames',{'Setting','Value'});

%% ================================================================
% 17. Export Excel Results
%% ================================================================

if isfile(output_file)

    delete(output_file);

end

result_tables = {
    ResultTable,                  'Ablation Results';
    OverallSummary,               'Overall Summary';
    MeanAccuracyTable,            'Mean Accuracy';
    StdAccuracyTable,             'Std Accuracy';
    BalancedAccuracyTable,        'Balanced Accuracy';
    BalancedAccuracyStdTable,     'Balanced Accuracy SD';
    MacroF1Table,                 'Macro F1';
    MacroF1StdTable,              'Macro F1 SD';
    BrierTable,                   'Brier Score';
    BrierStdTable,                'Brier SD';
    ClusterTable,                 'Selected c';
    ClusterStdTable,              'Selected c SD';
    CompressionTable,             'Compression Ratio';
    RuntimeTable,                 'Runtime ms';
    RuntimeStdTable,              'Runtime SD ms';
    SelectionTimeTable,           'Selection Time';
    RefitTimeTable,               'Refit Time';
    WeightTimeTable,              'Weight Time';
    EntropyTable,                 'Weight Entropy';
    EffectiveFeatureTable,        'Effective Features';
    InnerAccuracyTable,           'Inner Accuracy';
    AccuracyRankTable,            'Accuracy Ranks';
    BrierRankTable,               'Brier Ranks';
    FactorSummary,                'Indicator Summary';
    GlobalTests,                  'Global Tests';
    Final_ACC_Tests,              'Final Accuracy Tests';
    Final_Brier_Tests,            'Final Brier Tests';
    Planned_ACC_Tests,            'Planned Accuracy Tests';
    Planned_Brier_Tests,          'Planned Brier Tests';
    DatasetConfigTable,           'Dataset Config';
    ReproducibilityTable,         'Reproducibility';
    ValidationAudit,              'Validation Audit'
};

for i = 1:size(result_tables,1)

    writetable( ...
        result_tables{i,1}, ...
        output_file, ...
        'Sheet',result_tables{i,2});

end

if ~isempty(WithoutSoybean)

    writetable(WithoutSoybean,output_file, ...
        'Sheet','Without Soybean');

end

%% Export run-level accuracy and feature weights

for ds = 1:num_datasets

    name = char(dataset_names(ds));

    run_acc = reshape( ...
        RUN_ACC(ds,:,:), ...
        num_methods,num_runs).'*100;

    T = array2table(run_acc, ...
        'VariableNames',method_tags.');

    T = addvars(T,(1:num_runs).', ...
        'Before',1, ...
        'NewVariableNames','Run');

    writetable(T,output_file, ...
        'Sheet',['Runs_' name]);

    %% Feature weights

    d = dataset_info(ds,2);

    F = all_feature_weights{ds};

    W = reshape(mean(mean(F,1),2), ...
        num_methods,d).';

    FT = array2table(W(:,2:end), ...
        'VariableNames',method_tags(2:end).');

    FT = addvars(FT,(1:d).', ...
        'Before',1, ...
        'NewVariableNames','Feature');

    writetable(FT,output_file, ...
        'Sheet',['Weights_' name]);

end

%% ================================================================
% 18. Save Raw MAT Results
%% ================================================================

save(raw_mat_file, ...
    'datasets', ...
    'method_names','method_tags', ...
    'topology_modes','weight_modes', ...
    'num_runs','Kfold', ...
    'base_seed','run_seeds', ...
    'inner_opts', ...
    'inner_seed_offset','reliability_seed_offset', ...
    'dataset_info', ...
    'ACC','BRIER','TIME', ...
    'SELECTED_C','COMPRESSION','INNER_ACC', ...
    'SELECTION_TIME','REFIT_TIME','WEIGHT_TIME', ...
    'WEIGHT_ENTROPY','EFFECTIVE_FEATURES', ...
    'AUDIT_PASS', ...
    'RUN_ACC','RUN_BA','RUN_F1', ...
    'RUN_BRIER','RUN_TIME', ...
    'Mean_ACC','Std_ACC', ...
    'Mean_BA','Std_BA', ...
    'Mean_F1','Std_F1', ...
    'Mean_Brier','Std_Brier', ...
    'Mean_Time','Std_Time', ...
    'Mean_C','Std_C', ...
    'Mean_Compression','Mean_Inner_ACC', ...
    'Mean_Selection_Time','Mean_Refit_Time', ...
    'Mean_Weight_Time', ...
    'Mean_Weight_Entropy','Mean_Effective_Features', ...
    'Ranks_ACC','Ranks_Brier', ...
    'Average_Rank_ACC','Average_Rank_Brier', ...
    'all_run_results', ...
    'all_fold_assignment', ...
    'all_predictions','all_probabilities', ...
    'all_labels','all_class_names', ...
    'all_feature_weights', ...
    'all_validation','all_cluster_ids', ...
    'all_outer_train','all_outer_test', ...
    'OverallSummary','FactorSummary', ...
    'WithoutSoybean', ...
    'GlobalTests', ...
    'Final_ACC_Tests','Final_Brier_Tests', ...
    'Planned_ACC_Tests','Planned_Brier_Tests', ...
    'ValidationAudit','ReproducibilityTable', ...
    '-v7.3');

%% ================================================================
% 19. Publication-Ready PDF Figures
%
% Times New Roman
% No internal titles
% Vector PDF
%% ================================================================

colors = [
    0.45,0.45,0.45;
    0.35,0.55,0.75;
    0.25,0.65,0.50;
    0.85,0.55,0.25;
    0.65,0.40,0.70;
    0.30,0.65,0.75;
    0.75,0.25,0.25
];

%% 19.1 Classification Accuracy

draw_grouped_figure( ...
    Mean_ACC,dataset_names,method_names,colors, ...
    'Accuracy (%)',accuracy_pdf);

%% 19.2 Brier Score

draw_grouped_figure( ...
    Mean_Brier,dataset_names,method_names,colors, ...
    'Brier Score',brier_pdf);

%% 19.3 Compression Ratio

draw_grouped_figure( ...
    Mean_Compression,dataset_names,method_names,colors, ...
    'Compression Ratio (%)',compression_pdf);

%% 19.4 Average Ranks

fig = figure('Color','w', ...
    'Position',[100,100,1050,450]);

tl = tiledlayout(fig,1,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

%% Accuracy rank

ax = nexttile(tl);

[r,order] = sort(Average_Rank_ACC,'ascend');

b = barh(ax,r, ...
    'FaceColor','flat');

b.CData = colors(order,:);

set(ax, ...
    'YTick',1:num_methods, ...
    'YTickLabel',method_names(order), ...
    'YDir','reverse', ...
    'FontName','Times New Roman', ...
    'FontSize',12);

xlabel(ax,'Average Accuracy Rank');

xlim(ax,[0,num_methods+0.5]);

grid(ax,'on');

for i = 1:num_methods

    text(ax,r(i)+0.05,i, ...
        sprintf('%.2f',r(i)), ...
        'FontName','Times New Roman', ...
        'FontSize',11);

end

%% Brier rank

ax = nexttile(tl);

[r,order] = sort(Average_Rank_Brier,'ascend');

b = barh(ax,r, ...
    'FaceColor','flat');

b.CData = colors(order,:);

set(ax, ...
    'YTick',1:num_methods, ...
    'YTickLabel',method_names(order), ...
    'YDir','reverse', ...
    'FontName','Times New Roman', ...
    'FontSize',12);

xlabel(ax,'Average Brier Rank');

xlim(ax,[0,num_methods+0.5]);

grid(ax,'on');

for i = 1:num_methods

    text(ax,r(i)+0.05,i, ...
        sprintf('%.2f',r(i)), ...
        'FontName','Times New Roman', ...
        'FontSize',11);

end

exportgraphics(fig,rank_pdf, ...
    'ContentType','vector');

%% ================================================================
% 20. Final Console Summary
%% ================================================================

fprintf('\n\n============================================================\n');
fprintf('FINAL ABLATION RESULTS\n');
fprintf('============================================================\n');

disp(OverallSummary);

fprintf('\nIndicator-level descriptive comparison:\n');

disp(FactorSummary);

fprintf('\nGlobal statistical tests:\n');

disp(GlobalTests);

fprintf('\nComparisons against final AH-CWEC:\n');

disp(Final_ACC_Tests);

fprintf('\nPlanned indicator comparisons:\n');

disp(Planned_ACC_Tests);

if ~isempty(WithoutSoybean)

    fprintf('\nSensitivity analysis excluding Soybean:\n');

    disp(WithoutSoybean);

end

fprintf('\nValidation audits passed: %d/%d\n', ...
    sum(AUDIT_PASS(:)),numel(AUDIT_PASS));

fprintf('\n============================================================\n');
fprintf('Output files:\n');
fprintf('%s\n',output_file);
fprintf('%s\n',raw_mat_file);
fprintf('%s\n',accuracy_pdf);
fprintf('%s\n',brier_pdf);
fprintf('%s\n',rank_pdf);
fprintf('%s\n',compression_pdf);
fprintf('============================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Dataset Loading

function [X,y,classes] = load_dataset(filename,K)

    assert(isfile(filename), ...
        'Dataset not found: %s',filename);

    T = readtable(filename);

    [N,n_cols] = size(T);

    d = n_cols-1;

    assert(d >= 1, ...
        'No feature columns detected.');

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
        'Missing or nonnumeric features: %s',filename);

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


%% 2. Gaussian Parameter Estimation

function [means,stds] = estimate_gaussian(X,y,K)

    d = size(X,2);

    means = zeros(K,d);

    stds = zeros(K,d);

    for k = 1:K

        Xk = X(y == k,:);

        assert(~isempty(Xk), ...
            'Class %d is absent from training data.',k);

        means(k,:) = mean(Xk,1);

        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | ...
        stds <= 1e-12) = 1e-10;

end


%% 3. Shared Test BPA Generation

function B = generate_bpas(X,means,stds,K)

    [N,d] = size(X);

    nF = 2^K-1;

    B = cell(N,1);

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

            CBPA(f,:) = normalize_bba(m);

        end

        B{i} = CBPA;

    end

end


%% 4. Dempster Fusion and Pignistic Prediction

function [pred,betP] = fuse_and_predict(M,K,PPT)

    assert(~isempty(M),'Empty evidence matrix.');

    m = M(1,:);

    for q = 2:size(M,1)

        m = DS_matrix_combination(K,m,M(q,:));

    end

    m = normalize_bba(m);

    betP = m*PPT;

    [~,pred] = max(betP);

end


%% 5. Pignistic Transformation Matrix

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


%% 7. Balanced Accuracy and Macro-F1

function [BA,F1] = classification_metrics(C)

    TP = diag(C);

    precision = TP./max(sum(C,1).',1);

    recall = TP./max(sum(C,2),1);

    f1 = 2*precision.*recall./ ...
        max(precision+recall,eps);

    BA = mean(recall);

    F1 = mean(f1);

end


%% 8. Fold-Level Statistics

function result = aggregate_folds(A)

    D = size(A,1);

    M = size(A,2);

    result = nan(D,M);

    for ds = 1:D

        for m = 1:M

            v = reshape(A(ds,m,:,:),[],1);

            result(ds,m) = mean(v,'omitnan');

        end

    end

end


function result = aggregate_fold_std(A)

    D = size(A,1);

    M = size(A,2);

    result = nan(D,M);

    for ds = 1:D

        for m = 1:M

            v = reshape(A(ds,m,:,:),[],1);

            result(ds,m) = std(v,0,'omitnan');

        end

    end

end


%% 9. Construct Method-Level Tables

function T = make_method_table(A,methods,dataset_columns)

    T = array2table(A.', ...
        'VariableNames',dataset_columns);

    T = addvars(T,string(methods(:)), ...
        'Before',1, ...
        'NewVariableNames','Method');

    T.Average = mean(A,1,'omitnan').';

end


%% 10. Friedman and Iman-Davenport Tests

function [p,Q,F,p_ID] = friedman_analysis(A)

    [N,M] = size(A);

    if all(max(A,[],2)-min(A,[],2) < 1e-12)

        p = 1;
        Q = 0;
        F = 0;
        p_ID = 1;

        return;

    end

    [p,tbl,~] = friedman(A,1,'off');

    Q = tbl{2,5};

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

        p_ID = fcdf(F,df1,df2,'upper');

    end

end


%% 11. Wilcoxon-Holm Comparisons

function T = pairwise_analysis( ...
    A,pairs,methods,higher_better)

    n = size(pairs,1);

    Reference = strings(n,1);

    Alternative = strings(n,1);

    Improvement = zeros(n,1);

    Wins = zeros(n,1);

    Ties = zeros(n,1);

    Losses = zeros(n,1);

    RawP = nan(n,1);

    for i = 1:n

        a = pairs(i,1);

        b = pairs(i,2);

        Reference(i) = methods{a};

        Alternative(i) = methods{b};

        if higher_better

            diff = A(:,b)-A(:,a);

        else

            diff = A(:,a)-A(:,b);

        end

        diff = diff(isfinite(diff));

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

            RawP(i) = signrank( ...
                diff,0,'method','exact','tail','both');

        end

    end

    HolmP = holm_adjust(RawP);

    Significant = HolmP < 0.05;

    T = table( ...
        Reference,Alternative,Improvement, ...
        Wins,Ties,Losses,RawP,HolmP,Significant);

end


%% 12. Holm Correction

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


%% ================================================================
% 13. Nested and OOF Validation Audit
%% ================================================================

function v = audit_validation( ...
    model,y_train,outer_train,outer_test,opts)

    v = model.validation;

    N = numel(outer_train);

    L = opts.inner_folds;

    assert(isempty(intersect(outer_train,outer_test)), ...
        'Outer train/test overlap.');

    assert(strcmp(v.method,'nested-cross-validation'), ...
        'Unexpected validation protocol.');

    %% Audit final OOF reliability

    audit_oof(model.weight_diagnostics, ...
        y_train,opts.reliability_folds);

    if ~v.used

        assert(model.c_max == 1, ...
            'Nested validation unexpectedly absent.');

        v.index_audit_passed = true;

        return;

    end

    assert(numel(v.inner_train_indices) == L);

    assert(numel(v.inner_val_indices) == L);

    assert(numel(v.eval_indices) == L);

    assert(numel(v.inner_weight_diagnostics) == L);

    frequency = zeros(N,1);

    v.inner_train_global_indices = cell(L,1);

    v.inner_val_global_indices = cell(L,1);

    v.eval_global_indices = cell(L,1);

    for l = 1:L

        tr = v.inner_train_indices{l}(:);

        va = v.inner_val_indices{l}(:);

        ev = v.eval_indices{l}(:);

        validate_indices(tr,N);

        validate_indices(va,N);

        validate_indices(ev,N);

        assert(isempty(intersect(tr,va)), ...
            'Inner fitting/validation overlap.');

        assert(numel(union(tr,va)) == N, ...
            'Incomplete inner partition.');

        assert(all(ismember(ev,va)), ...
            'Evaluation samples outside validation.');

        assert(numel(ev) <= opts.max_eval_samples, ...
            'Evaluation sample limit exceeded.');

        tr_global = outer_train(tr);

        va_global = outer_train(va);

        ev_global = outer_train(ev);

        assert(isempty(intersect( ...
            [tr_global;va_global;ev_global],outer_test)), ...
            'Outer test samples entered nested training.');

        assert(v.inner_train_size(l) == numel(tr));

        assert(v.inner_val_size(l) == numel(va));

        assert(v.eval_size(l) == numel(ev));

        %% Independent Level-3 reliability estimation

        audit_oof( ...
            v.inner_weight_diagnostics{l}, ...
            y_train(tr),opts.reliability_folds);

        v.inner_train_global_indices{l} = tr_global;

        v.inner_val_global_indices{l} = va_global;

        v.eval_global_indices{l} = ev_global;

        frequency(va) = frequency(va)+1;

    end

    assert(all(frequency == 1), ...
        'Inner validation folds are not exhaustive.');

    v.index_audit_passed = true;

end


%% 14. OOF Reliability Audit

function audit_oof(info,y,requested_folds)

    y = y(:);

    counts = accumarray(y,1);

    L = min(requested_folds,min(counts));

    assignment = info.oof_assignment(:);

    assert(info.actual_oof_folds == L && L >= 2, ...
        'Incorrect reliability fold count.');

    assert(numel(assignment) == numel(y), ...
        'Incorrect OOF assignment size.');

    assert(all(ismember(assignment,1:L)), ...
        'Invalid OOF assignments.');

    for l = 1:L

        tr = assignment ~= l;

        va = assignment == l;

        assert(any(tr) && any(va), ...
            'Empty OOF subset.');

        assert(numel(unique(y(tr))) == ...
            numel(unique(y)), ...
            'Missing class in OOF fitting data.');

    end

    assert(all(isfinite(info.oof_balanced_accuracy)), ...
        'Invalid OOF Balanced Accuracy.');

    assert(max(abs( ...
        info.alpha_f(:)- ...
        info.oof_balanced_accuracy(:))) <= 1e-12, ...
        'Reliability indicator is not OOF Balanced Accuracy.');

end


%% 15. Validate Local Indices

function validate_indices(idx,N)

    assert(~isempty(idx));

    assert(all(isfinite(idx)));

    assert(all(idx == floor(idx)));

    assert(all(idx >= 1 & idx <= N));

    assert(numel(unique(idx)) == numel(idx));

end


%% ================================================================
% 16. Verify Shared Validation Protocol
%% ================================================================

function check_shared_protocol(reference,current)

    a = reference.validation;

    b = current.validation;

    assert(a.used == b.used, ...
        'Different nested-validation settings.');

    assert(isequal( ...
        a.inner_train_indices, ...
        b.inner_train_indices), ...
        'Different inner fitting partitions.');

    assert(isequal( ...
        a.inner_val_indices, ...
        b.inner_val_indices), ...
        'Different inner validation partitions.');

    assert(isequal( ...
        a.eval_indices,b.eval_indices), ...
        'Different inner evaluation samples.');

    %% Final OOF reliability must be identical

    check_reliability( ...
        reference.weight_diagnostics, ...
        current.weight_diagnostics);

    %% Inner OOF reliability must also be identical

    for l = 1:numel(a.inner_weight_diagnostics)

        check_reliability( ...
            a.inner_weight_diagnostics{l}, ...
            b.inner_weight_diagnostics{l});

    end

end


function check_reliability(a,b)

    assert(isequal( ...
        a.oof_assignment,b.oof_assignment), ...
        'Different OOF reliability partitions.');

    assert(a.actual_oof_folds == b.actual_oof_folds, ...
        'Different OOF fold counts.');

    assert(max(abs( ...
        a.oof_balanced_accuracy(:)- ...
        b.oof_balanced_accuracy(:))) <= 1e-12, ...
        'Different OOF Balanced Accuracy estimates.');

end


%% ================================================================
% 17. Verify Shared Weights for Matched Discriminability
%% ================================================================

function check_shared_weights(reference,current)

    assert(strcmp(reference.weight_mode, ...
        current.weight_mode), ...
        'Different discriminability modes.');

    assert(max(abs( ...
        reference.base_w(:)- ...
        current.base_w(:))) <= 1e-12, ...
        'Topology changes unexpectedly altered weights.');

    a = reference.validation;

    b = current.validation;

    for l = 1:numel(a.inner_weight_diagnostics)

        wa = a.inner_weight_diagnostics{l}.base_w;

        wb = b.inner_weight_diagnostics{l}.base_w;

        assert(max(abs(wa(:)-wb(:))) <= 1e-12, ...
            'Different inner-fold feature weights.');

    end

end


%% ================================================================
% 18. Verify Original W2/W4 Implementation
%% ================================================================

function check_reference_implementation( ...
    model,X,y,means,stds,K,mode,sim_mode,opts,CBPA)

    old_model = ClusterCompress_Nested_Weight( ...
        'train',X,y,means,stds,K, ...
        mode,'auto',sim_mode,opts);

    %% Check feature weights

    assert(max(abs( ...
        old_model.base_w(:)-model.base_w(:))) <= 1e-12, ...
        'Original W2/W4 feature weights differ.');

    %% Check selected cluster count

    assert(old_model.c == model.c, ...
        'Original W2/W4 cluster count differs.');

    %% Check partition independently of cluster numbering

    id_old = old_model.cluster_id(:);

    id_new = model.cluster_id(:);

    P_old = id_old == id_old.';

    P_new = id_new == id_new.';

    assert(isequal(P_old,P_new), ...
        'Original W2/W4 cluster partition differs.');

    %% Check compressed BPAs after aligning cluster labels

    B_old = ClusterCompress_Nested_Weight( ...
        'compress',CBPA,old_model);

    B_new = ClusterCompress_Nested_Ablation( ...
        'compress',CBPA,model);

    for q = 1:model.c

        feature = model.members{q}(1);

        old_q = id_old(feature);

        assert(max(abs( ...
            B_old(old_q,:)-B_new(q,:))) <= 1e-10, ...
            'Original W2/W4 compressed BPA differs.');

    end

    %% Check inner search candidates and scores

    a = old_model.validation;

    b = model.validation;

    assert(isequal( ...
        a.coarse_candidates,b.coarse_candidates), ...
        'Original coarse-search candidates differ.');

    assert(isequal( ...
        a.fine_candidates,b.fine_candidates), ...
        'Original fine-search candidates differ.');

    assert(all(abs( ...
        a.coarse_scores(:)-b.coarse_scores(:)) <= 1e-12), ...
        'Original coarse-search scores differ.');

    assert(all(abs( ...
        a.fine_scores(:)-b.fine_scores(:)) <= 1e-12), ...
        'Original fine-search scores differ.');

end


%% ================================================================
% 19. Grouped Bar Figure
%% ================================================================

function draw_grouped_figure( ...
    Y,dataset_names,method_names,colors,ylab,filename)

    fig = figure('Color','w', ...
        'Position',[100,100,1300,530]);

    ax = axes(fig);

    % Explicit x coordinates also support single-dataset debugging.

    b = bar(ax, ...
        1:size(Y,1),Y,'grouped');

    for m = 1:numel(b)

        b(m).FaceColor = colors(m,:);

    end

    set(ax, ...
        'XTick',1:numel(dataset_names), ...
        'XTickLabel',dataset_names, ...
        'XTickLabelRotation',20, ...
        'FontName','Times New Roman', ...
        'FontSize',12, ...
        'LineWidth',0.8, ...
        'Box','on');

    xlabel(ax,'Dataset');

    ylabel(ax,ylab);

    legend(ax,method_names, ...
        'Location','northoutside', ...
        'Orientation','horizontal', ...
        'NumColumns',4, ...
        'FontName','Times New Roman', ...
        'FontSize',11);

    grid(ax,'on');

    ax.GridAlpha = 0.15;

    exportgraphics(fig,filename, ...
        'ContentType','vector');

end