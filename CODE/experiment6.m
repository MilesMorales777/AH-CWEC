%% ================================================================
% Experiment_C_Controlled_Dependence.m
%
% Experiment C:
% Controlled Analysis of Evidential Redundancy
% and Discriminative Information Preservation
%
% Final AH-CWEC:
%   Reliability      : OOF Balanced Accuracy
%   Discriminability : Mutual Information
%   Topology         : Kendall
%   Linkage          : Average
%   Model selection  : Nested Cross-Validation
%
% Compared methods:
%   1. Full D-S
%   2. AH-CWEC-Kendall
%   3. AH-CWEC-Conditional-Kendall
%   4. AH-CWEC-MI
%
% Scenarios:
%   A. Genuine redundancy
%   B. Class-induced marginal dependence
%   C. Nonlinear dependence
%   D. Correlated but complementary information
%
% Dependencies:
%   Gaussian_BPA.m
%   DS_matrix_combination.m
%   ClusterCompress_Nested_Weight.m (final W4 implementation)
%   Statistics and Machine Learning Toolbox
%
% Outputs are saved in the parent directory.
%% ================================================================

clc;
clear;
close all;

%% 1. Global Configuration

num_runs = 20;
outer_folds = 5;
base_seed = 2026;

num_samples = 240;

opts = struct();

opts.inner_folds = 3;
opts.reliability_folds = 3;

opts.max_eval_samples = 250;
opts.num_coarse_steps = 12;
opts.fine_radius = 2;

opts.epsilon0 = 1e-12;
opts.epsilon1 = 1e-6;

opts.mi_bins = 10;
opts.ece_bins = 10;

opts.inner_seed = [];
opts.reliability_seed = [];

% The default method always uses the final W4 implementation.
% Check equivalence with the topology-control implementation on the first
% fold of each setting (outside reported method runtime).
opts.weight_mode = 'W4';
check_original_W4 = true;

method_names = {
    'Full D-S'
    'AH-CWEC-Kendall'
    'AH-CWEC-Conditional-Kendall'
    'AH-CWEC-MI'
};

topology_modes = {
    'none'
    'kendall'
    'conditional-kendall'
    'mi'
};

num_methods = numel(method_names);

colors = [
    0.40, 0.40, 0.40;
    0.20, 0.45, 0.75;
    0.20, 0.65, 0.45;
    0.85, 0.45, 0.20
];

markers = {'o', 's', '^', 'd'};

%% 2. Path Configuration

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);

addpath(code_dir);

required_functions = {
    'Gaussian_BPA'
    'DS_matrix_combination'
    'ClusterCompress_Nested_Weight'
};

for i = 1:numel(required_functions)

    assert(exist(required_functions{i}, 'file') ~= 0, ...
        'Missing dependency: %s.m', ...
        required_functions{i});

end

excel_file = fullfile(parent_dir, ...
    'Experiment_C_Controlled_Dependence_Final.xlsx');

mat_file = fullfile(parent_dir, ...
    'Experiment_C_Controlled_Dependence_Final.mat');

pdf_A = fullfile(parent_dir, ...
    'Experiment_C_A_Redundancy_Final.pdf');

pdf_B = fullfile(parent_dir, ...
    'Experiment_C_B_ClassInduced_Final.pdf');

pdf_C = fullfile(parent_dir, ...
    'Experiment_C_C_Nonlinear_Final.pdf');

pdf_D = fullfile(parent_dir, ...
    'Experiment_C_D_Complementarity_Final.pdf');

pdf_summary = fullfile(parent_dir, ...
    'Experiment_C_Overall_Summary_Final.pdf');

pdf_dependence = fullfile(parent_dir, ...
    'Experiment_C_Residual_Dependence_Final.pdf');

%% 3. Simulation Configuration

% Scenario A:
% Number of redundant copies, noise level and direction.
%
% direction = +1: positively correlated copies
% direction = -1: negatively correlated copies

copy_levels = [0, 2, 4, 6, 8];

noise_levels = [0, 0.2, 0.5];

directions = [1, -1];

% Scenario B:
% Class-induced marginal correlation.
% Features are independent conditional on the class.

separation_levels = [0.25, 0.50, 1.00, 1.50, 2.00];

% Scenario C:
% X2 = (1-lambda)*U + lambda*U^2 + noise.
% Increasing lambda introduces nonmonotonic dependence.

nonlinear_levels = [0, 0.25, 0.50, 0.75, 1.00];

% Scenario D:
% Shared nuisance variation induces correlation between
% features containing complementary class information.

shared_noise_levels = [0, 0.25, 0.50, 0.75, 1.00];

%% 4. Construct Simulation Settings

settings = struct( ...
    'scenario', {}, ...
    'description', {}, ...
    'parameter', {}, ...
    'copies', {}, ...
    'noise', {}, ...
    'direction', {});

%% Scenario A

% Include the no-copy reference only once.

settings(end+1) = make_setting( ...
    'A', 'Genuine redundancy', ...
    0, 0, 0, 1);

for direction = directions

    for noise = noise_levels

        for copies = copy_levels(2:end)

            settings(end+1) = make_setting( ...
                'A', 'Genuine redundancy', ...
                copies, copies, noise, direction);

        end

    end

end

%% Scenario B

for separation = separation_levels

    settings(end+1) = make_setting( ...
        'B', 'Class-induced dependence', ...
        separation, 0, NaN, NaN);

end

%% Scenario C

for lambda = nonlinear_levels

    settings(end+1) = make_setting( ...
        'C', 'Nonlinear dependence', ...
        lambda, 0, NaN, NaN);

end

%% Scenario D

for shared_noise = shared_noise_levels

    settings(end+1) = make_setting( ...
        'D', 'Complementary information', ...
        shared_noise, 0, NaN, NaN);

end

num_settings = numel(settings);

% Quick debugging:
% num_runs = 1;
% settings = settings([1, 2, 26, 31, 36]);
% num_settings = numel(settings);

fprintf('============================================================\n');
fprintf('Experiment C: Controlled Dependence Analysis\n');
fprintf('============================================================\n');
fprintf('Settings       : %d\n', num_settings);
fprintf('Methods        : %d\n', num_methods);
fprintf('Runs           : %d\n', num_runs);
fprintf('Samples/run    : %d\n', num_samples);
fprintf('Outer CV       : %d-fold\n', outer_folds);
fprintf('Inner CV       : %d-fold\n', opts.inner_folds);
fprintf('Reliability CV : %d-fold\n', opts.reliability_folds);
fprintf('Weighting      : OOF Balanced Accuracy + MI\n');
fprintf('Output path    : %s\n', parent_dir);
fprintf('============================================================\n');

%% 5. Result Containers
%
% Dimensions:
%   setting x method x run x outer fold

dims = [num_settings, num_methods, ...
    num_runs, outer_folds];

ACC = nan(dims);
BRIER = nan(dims);

BALANCED_ACC = nan(dims);
MACRO_F1 = nan(dims);

ECE = nan(dims);
CONFIDENCE = nan(dims);

TIME = nan(dims);

SELECTED_C = nan(dims);
COMPRESSION = nan(dims);

INNER_ACC = nan(dims);

% Ground-truth pair recovery.
REDUNDANT_RECALL = nan(dims);
REDUNDANT_PRECISION = nan(dims);
REDUNDANT_F1 = nan(dims);

FALSE_MERGE_RATE = nan(dims);

% Whether the designated diagnostic feature pair is merged.
TARGET_PAIR_MERGED = nan(dims);

% Training-set topology diagnostics.
TARGET_MARGINAL_KENDALL = nan(dims);
TARGET_CONDITIONAL_KENDALL = nan(dims);
TARGET_NMI = nan(dims);
TARGET_TOPOLOGY_SIMILARITY = nan(dims);

% Held-out evidence association diagnostics.
PRE_DEPENDENCE = nan(dims);
POST_DEPENDENCE = nan(dims);

PRE_INTERCLUSTER_DEPENDENCE = nan(dims);
POST_INTERCLUSTER_DEPENDENCE = nan(dims);

DEPENDENCE_REDUCTION = nan(dims);

% Training-time diagnostics.
WEIGHT_TIME = nan(dims);
TOPOLOGY_TIME = nan(dims);
SELECTION_TIME = nan(dims);
REFIT_TIME = nan(dims);

VALIDATION_AUDIT = false(dims);

% Run-level results calculated from complete OOF predictions.
RUN_ACC = nan(num_settings, num_methods, num_runs);

RUN_BA = nan(num_settings, num_methods, num_runs);

RUN_F1 = nan(num_settings, num_methods, num_runs);

RUN_BRIER = nan(num_settings, num_methods, num_runs);

RUN_ECE = nan(num_settings, num_methods, num_runs);

% Independent diagnostic oracle for Scenario D.
ORACLE_JOINT_ACC = nan(num_settings, num_runs);
ORACLE_SINGLE1_ACC = nan(num_settings, num_runs);
ORACLE_SINGLE2_ACC = nan(num_settings, num_runs);

% Raw records.
all_cluster_ids = cell(dims);

all_feature_weights = cell(dims);

all_validation_records = cell(dims);

all_predictions = cell(num_settings, num_runs);

all_probabilities = cell(num_settings, num_runs);

all_true_labels = cell(num_settings, num_runs);

all_fold_assignments = cell(num_settings, num_runs);

all_ground_truth = cell(num_settings, num_runs);

all_feature_data = cell(num_settings, num_runs);

%% ================================================================
% 6. Main Simulation Loop
%% ================================================================

for s = 1:num_settings

    setting = settings(s);

    fprintf('\n############################################################\n');
    fprintf('Setting %d/%d | Scenario %s\n', ...
        s, num_settings, setting.scenario);

    fprintf('%s | Parameter=%.2f\n', ...
        setting.description, setting.parameter);

    if strcmp(setting.scenario, 'A')

        fprintf('Copies=%d | Noise=%.2f | Direction=%+d\n', ...
            setting.copies, setting.noise, setting.direction);

    end

    fprintf('############################################################\n');

    for run = 1:num_runs

        %% 6.1 Generate controlled simulation data
        %
        % The same simulation seed is used across settings.
        % This provides paired underlying random variables
        % wherever the scenario generator permits.

        simulation_seed = base_seed+run-1;

        rng(simulation_seed, 'twister');

        [X, y, truth] = generate_simulation_data( ...
            setting, num_samples);

        [N, d] = size(X);

        K = numel(unique(y));

        PPT = build_ppt(K);

        all_ground_truth{s, run} = truth;
        all_feature_data{s, run} = X;

        %% 6.2 Shared outer CV partition

        rng(simulation_seed+10000, 'twister');

        cv = cvpartition(y, ...
            'KFold', outer_folds);

        Predictions = zeros(N, num_methods);

        Probabilities = zeros(N, K, num_methods);

        FoldAssignment = zeros(N, 1);

        oracle_joint_pred = zeros(N, 1);
        oracle_single1_pred = zeros(N, 1);
        oracle_single2_pred = zeros(N, 1);

        %% 6.3 Outer cross-validation

        for fold = 1:outer_folds

            tr = training(cv, fold);
            te = test(cv, fold);

            assert(~any(tr & te), ...
                'Outer training/test overlap.');

            assert(all(tr | te), ...
                'Incomplete outer data partition.');

            X_train = X(tr, :);
            y_train = y(tr);

            X_test = X(te, :);
            y_test = y(te);

            n_test = numel(y_test);

            FoldAssignment(te) = fold;

            %% Independent inner and reliability seeds

            fold_opts = opts;

            fold_opts.inner_seed = ...
                base_seed+20000+ ...
                (run-1)*outer_folds+fold;

            fold_opts.reliability_seed = ...
                fold_opts.inner_seed+50000;

            %% Shared Gaussian parameter estimation

            t_common = tic;

            [means, stds] = estimate_gaussian( ...
                X_train, y_train, K);

            CBPA_test = generate_bpas( ...
                X_test, means, stds, K);

            common_time = toc(t_common);

            %% Shared topology diagnostics
            %
            % Calculated on outer training data only.

            R_marginal = ...
                kendall_similarity(X_train);

            R_conditional = ...
                conditional_kendall_similarity( ...
                    X_train, y_train, K);

            R_mi = ...
                normalized_mi_similarity( ...
                    X_train, fold_opts.mi_bins);

            pair = truth.target_pair;

            if isempty(pair)

                target_tau = NaN;
                target_cond_tau = NaN;
                target_nmi = NaN;

            else

                target_tau = ...
                    R_marginal(pair(1), pair(2));

                target_cond_tau = ...
                    R_conditional(pair(1), pair(2));

                target_nmi = ...
                    R_mi(pair(1), pair(2));

            end

            %% Feature-level pignistic probabilities
            %
            % These are used only for held-out diagnostics.

            FeatureBetP = zeros(n_test, d, K);

            for j = 1:n_test

                P_feature = CBPA_test{j}*PPT;

                FeatureBetP(j, :, :) = ...
                    reshape(P_feature, 1, d, K);

            end

            R_feature = conditional_betp_association( ...
                FeatureBetP, y_test, K);

            pre_dependence = mean_off_diagonal(R_feature);

            %% One-hot labels for Brier score

            Y_true = zeros(n_test, K);

            Y_true(sub2ind([n_test, K], ...
                (1:n_test).', y_test)) = 1;

            %% ====================================================
            % 7. Compare Four Methods
            %% ====================================================

            reference_validation = [];

            reference_weight = [];

            for m = 1:num_methods

                topology = topology_modes{m};

                try

                    %% 7.1 Training: authoritative final W4 for Kendall
                    t_train = tic;
                    final_core = [];
                    if m == 1
                        model = identity_model(d,K);
                        model.validation = struct('used',false);
                        model.inner_val_accuracy = NaN;
                        model.weight_time = 0;
                        model.topology_time = 0;
                        model.selection_time = 0;
                        model.refit_time = 0;
                        model.base_w = ones(d,1);
                    elseif m == 2
                        final_core = ClusterCompress_Nested_Weight( ...
                            'train',X_train,y_train,means,stds,K, ...
                            'default','auto','exact',fold_opts);
                    else
                        model = train_AHCWEC_W4( ...
                            X_train,y_train,means,stds,K,topology,fold_opts);
                    end
                    train_time = toc(t_train);

                    % Adapt diagnostics only; do not retrain or replace the
                    % final core's selected cluster partition or weights.
                    if m == 2
                        model = adapt_final_W4(final_core,R_marginal, ...
                            size(X_train,1),d,K,fold_opts);
                    end

                    %% 7.2 Untimed consistency check of topology controls
                    if check_original_W4 && m == 2 && run == 1 && fold == 1
                        control = train_AHCWEC_W4(X_train,y_train, ...
                            means,stds,K,'kendall',fold_opts);
                        assert(control.c == model.c, ...
                            'Final W4/control selected c differs.');
                        assert(max(abs(control.base_w(:)-model.base_w(:))) <= 1e-10, ...
                            'Final W4/control feature weights differ.');
                        assert(isequal(control.cluster_id(:)==control.cluster_id(:).', ...
                            model.cluster_id(:)==model.cluster_id(:).'), ...
                            'Final W4/control cluster memberships differ.');
                        assert(abs(control.inner_val_accuracy-model.inner_val_accuracy)<=1e-10, ...
                            'Final W4/control inner validation score differs.');
                        B1 = ClusterCompress_Nested_Weight('compress',CBPA_test{1},final_core);
                        B2 = compress_evidence(CBPA_test{1},control);
                        for q = 1:model.c
                            r = control.cluster_id(model.members{q}(1));
                            assert(max(abs(B1(q,:)-B2(r,:))) <= 1e-10, ...
                                'Final W4/control compressed BPA differs.');
                        end
                        fprintf('    Final W4/control consistency: PASS\n');
                    end

                    %% 7.3 Validation audit

                    if m > 1

                        audit_nested_model( ...
                            model, y_train, ...
                            fold_opts);

                        if m == 2

                            reference_validation = ...
                                model.validation;

                            reference_weight = ...
                                model.base_w;

                        else

                            % All AH-CWEC variants must share
                            % identical reliability estimates.

                            assert(max(abs( ...
                                model.base_w-reference_weight)) ...
                                <= 1e-12, ...
                                'Different final feature weights.');

                            assert(isequal( ...
                                model.validation.train_indices, ...
                                reference_validation.train_indices), ...
                                'Different inner training subsets.');

                            assert(isequal( ...
                                model.validation.val_indices, ...
                                reference_validation.val_indices), ...
                                'Different inner validation subsets.');

                            assert(isequal( ...
                                model.validation.eval_indices, ...
                                reference_validation.eval_indices), ...
                                'Different inner evaluation subsets.');

                            assert(isequaln( ...
                                model.validation.inner_oof_assignment, ...
                                reference_validation.inner_oof_assignment), ...
                                'Different reliability folds.');

                            for l = 1:fold_opts.inner_folds

                                assert(max(abs( ...
                                    model.validation.inner_base_w{l}- ...
                                    reference_validation.inner_base_w{l})) ...
                                    <= 1e-12, ...
                                    'Different inner feature weights.');

                            end

                        end

                    end

                    VALIDATION_AUDIT(s, m, run, fold) = true;

                    %% 7.4 Independent outer-test evaluation

                    t_test = tic;

                    pred = zeros(n_test, 1);

                    prob = zeros(n_test, K);

                    ClusterBetP = zeros(n_test, model.c, K);

                    for j = 1:n_test

                        if m == 2
                            B_cluster = ClusterCompress_Nested_Weight( ...
                                'compress',CBPA_test{j},final_core);
                        else
                            B_cluster = compress_evidence(CBPA_test{j},model);
                        end

                        [pred(j), prob(j, :)] = ...
                            fuse_and_predict( ...
                                B_cluster, K, PPT);

                        P_cluster = B_cluster*PPT;

                        ClusterBetP(j, :, :) = ...
                            reshape( ...
                                P_cluster, 1, model.c, K);

                    end

                    test_time = toc(t_test);

                    %% 7.5 Classification metrics

                    C = confusionmat( ...
                        y_test, pred, 'Order', 1:K);

                    [ba, macro_f1] = ...
                        classification_metrics(C);

                    ACC(s, m, run, fold) = ...
                        mean(pred == y_test);

                    BALANCED_ACC(s, m, run, fold) = ba;

                    MACRO_F1(s, m, run, fold) = macro_f1;

                    BRIER(s, m, run, fold) = ...
                        mean(sum((prob-Y_true).^2, 2));

                    ECE(s, m, run, fold) = ...
                        expected_calibration_error( ...
                            prob, y_test, opts.ece_bins);

                    CONFIDENCE(s, m, run, fold) = ...
                        mean(max(prob, [], 2));

                    TIME(s, m, run, fold) = ...
                        common_time+train_time+test_time;

                    Predictions(te, m) = pred;

                    Probabilities(te, :, m) = prob;

                    %% 7.6 Compression metrics

                    SELECTED_C(s, m, run, fold) = model.c;

                    COMPRESSION(s, m, run, fold) = ...
                        1-model.c/d;

                    INNER_ACC(s, m, run, fold) = ...
                        model.inner_val_accuracy;

                    %% 7.7 Ground-truth clustering diagnostics

                    [red_recall, red_precision, red_f1, ...
                        false_merge] = ...
                        pairwise_clustering_metrics( ...
                            model.cluster_id, truth);

                    REDUNDANT_RECALL(s, m, run, fold) = ...
                        red_recall;

                    REDUNDANT_PRECISION(s, m, run, fold) = ...
                        red_precision;

                    REDUNDANT_F1(s, m, run, fold) = ...
                        red_f1;

                    FALSE_MERGE_RATE(s, m, run, fold) = ...
                        false_merge;

                    if ~isempty(pair)

                        TARGET_PAIR_MERGED(s, m, run, fold) = ...
                            model.cluster_id(pair(1)) == ...
                            model.cluster_id(pair(2));

                    end

                    TARGET_MARGINAL_KENDALL(s,m,run,fold) = ...
                        target_tau;

                    TARGET_CONDITIONAL_KENDALL(s,m,run,fold) = ...
                        target_cond_tau;

                    TARGET_NMI(s,m,run,fold) = ...
                        target_nmi;

                    if m > 1 && ~isempty(pair)

                        TARGET_TOPOLOGY_SIMILARITY( ...
                            s,m,run,fold) = ...
                            model.similarity(pair(1), pair(2));

                    end

                    %% 7.8 Residual conditional evidence association
                    %
                    % Diagnostic only:
                    % conditional absolute rank association
                    % between held-out BetP components.
                    %
                    % This does not establish DS independence.

                    if m == 1

                        R_cluster = R_feature;

                    else

                        R_cluster = ...
                            conditional_betp_association( ...
                                ClusterBetP, y_test, K);

                    end

                    post_dependence = ...
                        mean_off_diagonal(R_cluster);

                    [pre_inter, post_inter] = ...
                        matched_intercluster_association( ...
                            R_feature, R_cluster, model.members);

                    PRE_DEPENDENCE(s,m,run,fold) = ...
                        pre_dependence;

                    POST_DEPENDENCE(s,m,run,fold) = ...
                        post_dependence;

                    PRE_INTERCLUSTER_DEPENDENCE(s,m,run,fold) = ...
                        pre_inter;

                    POST_INTERCLUSTER_DEPENDENCE(s,m,run,fold) = ...
                        post_inter;

                    if isfinite(pre_inter) && ...
                            isfinite(post_inter)

                        DEPENDENCE_REDUCTION(s,m,run,fold) = ...
                            pre_inter-post_inter;

                    end

                    %% 7.9 Runtime breakdown

                    WEIGHT_TIME(s,m,run,fold) = ...
                        model.weight_time;

                    TOPOLOGY_TIME(s,m,run,fold) = ...
                        model.topology_time;

                    SELECTION_TIME(s,m,run,fold) = ...
                        model.selection_time;

                    REFIT_TIME(s,m,run,fold) = ...
                        model.refit_time;

                    %% 7.10 Raw records

                    all_cluster_ids{s,m,run,fold} = ...
                        model.cluster_id;

                    all_feature_weights{s,m,run,fold} = ...
                        model.base_w/sum(model.base_w);

                    all_validation_records{s,m,run,fold} = ...
                        model.validation;

                catch ME

                    fprintf('\n[EXPERIMENT ERROR]\n');
                    fprintf('Scenario: %s\n', setting.scenario);
                    fprintf('Setting : %d\n', s);
                    fprintf('Run     : %d\n', run);
                    fprintf('Fold    : %d\n', fold);
                    fprintf('Method  : %s\n', method_names{m});
                    fprintf('Reason  : %s\n', ME.message);

                    rethrow(ME);

                end

            end

            %% 7.11 Independent complementarity diagnostic
            %
            % A regularized joint Gaussian classifier and two
            % single-feature classifiers are evaluated on exactly
            % the same outer-test samples.
            %
            % These are diagnostic references, not additional
            % formal AH-CWEC comparison methods.

            if strcmp(setting.scenario, 'D')

                joint_model = fitcdiscr( ...
                    X_train(:, 1:2), y_train, ...
                    'DiscrimType', 'linear', ...
                    'Gamma', 0.01, ...
                    'Prior', 'uniform');

                oracle_joint_pred(te) = ...
                    predict(joint_model, X_test(:, 1:2));

                oracle_single1_pred(te) = ...
                    gaussian_single_prediction( ...
                        X_test(:, 1), ...
                        means(:, 1), ...
                        stds(:, 1), K);

                oracle_single2_pred(te) = ...
                    gaussian_single_prediction( ...
                        X_test(:, 2), ...
                        means(:, 2), ...
                        stds(:, 2), K);

            end

        end

        %% ========================================================
        % 8. Run-Level Metrics
        %% ========================================================

        assert(all(Predictions(:) >= 1 & ...
                   Predictions(:) <= K), ...
            'Incomplete out-of-fold predictions.');

        assert(all(FoldAssignment > 0), ...
            'Incomplete outer-fold assignments.');

        Y_all = zeros(N, K);

        Y_all(sub2ind([N, K], ...
            (1:N).', y)) = 1;

        for m = 1:num_methods

            pred = Predictions(:, m);

            prob = Probabilities(:, :, m);

            C = confusionmat(y, pred, ...
                'Order', 1:K);

            [ba, f1] = classification_metrics(C);

            RUN_ACC(s,m,run) = mean(pred == y);

            RUN_BA(s,m,run) = ba;

            RUN_F1(s,m,run) = f1;

            RUN_BRIER(s,m,run) = ...
                mean(sum((prob-Y_all).^2, 2));

            RUN_ECE(s,m,run) = ...
                expected_calibration_error( ...
                    prob, y, opts.ece_bins);

        end

        if strcmp(setting.scenario, 'D')

            ORACLE_JOINT_ACC(s,run) = ...
                mean(oracle_joint_pred == y);

            ORACLE_SINGLE1_ACC(s,run) = ...
                mean(oracle_single1_pred == y);

            ORACLE_SINGLE2_ACC(s,run) = ...
                mean(oracle_single2_pred == y);

        end

        all_predictions{s,run} = Predictions;

        all_probabilities{s,run} = Probabilities;

        all_true_labels{s,run} = y;

        all_fold_assignments{s,run} = FoldAssignment;

        %% Run-level console output

        fprintf('Run %02d/%02d | ', run, num_runs);

        for m = 1:num_methods

            fprintf('M%d: %.2f%%', ...
                m, 100*RUN_ACC(s,m,run));

            if m < num_methods
                fprintf(' | ');
            end

        end

        fprintf('\n');

    end

end

%% ================================================================
% 9. Aggregate Results
%% ================================================================

assert(all(VALIDATION_AUDIT(:)), ...
    'One or more validation audits failed.');

Mean_ACC = 100*mean(RUN_ACC, 3);
Std_ACC = 100*std(RUN_ACC, 0, 3);

Mean_BA = 100*mean(RUN_BA, 3);
Std_BA = 100*std(RUN_BA, 0, 3);

Mean_F1 = 100*mean(RUN_F1, 3);

Mean_Brier = mean(RUN_BRIER, 3);
Std_Brier = std(RUN_BRIER, 0, 3);

Mean_ECE = 100*mean(RUN_ECE, 3);

Mean_Confidence = aggregate_folds(CONFIDENCE)*100;

Mean_C = aggregate_folds(SELECTED_C);

Std_C = aggregate_fold_std(SELECTED_C);

Mean_Compression = aggregate_folds(COMPRESSION)*100;

Mean_Time = aggregate_folds(TIME)*1000;

Mean_Inner_ACC = aggregate_folds(INNER_ACC)*100;

Mean_RedRecall = aggregate_folds(REDUNDANT_RECALL)*100;

Mean_RedPrecision = ...
    aggregate_folds(REDUNDANT_PRECISION)*100;

Mean_RedF1 = aggregate_folds(REDUNDANT_F1)*100;

Mean_FalseMerge = aggregate_folds(FALSE_MERGE_RATE)*100;

Mean_TargetMerge = aggregate_folds(TARGET_PAIR_MERGED)*100;

Mean_MarginalKendall = ...
    aggregate_folds(TARGET_MARGINAL_KENDALL);

Mean_ConditionalKendall = ...
    aggregate_folds(TARGET_CONDITIONAL_KENDALL);

Mean_TargetNMI = aggregate_folds(TARGET_NMI);

Mean_TargetTopology = ...
    aggregate_folds(TARGET_TOPOLOGY_SIMILARITY);

Mean_PreDep = aggregate_folds(PRE_DEPENDENCE);

Mean_PostDep = aggregate_folds(POST_DEPENDENCE);

Mean_PreInterDep = ...
    aggregate_folds(PRE_INTERCLUSTER_DEPENDENCE);

Mean_PostInterDep = ...
    aggregate_folds(POST_INTERCLUSTER_DEPENDENCE);

Mean_DepReduction = ...
    aggregate_folds(DEPENDENCE_REDUCTION);

Mean_WeightTime = aggregate_folds(WEIGHT_TIME)*1000;

Mean_TopologyTime = aggregate_folds(TOPOLOGY_TIME)*1000;

Mean_SelectionTime = aggregate_folds(SELECTION_TIME)*1000;

Mean_RefitTime = aggregate_folds(REFIT_TIME)*1000;

% Fraction of outer folds with fewer than two output sources.
% Intercluster dependence is undefined for these folds.

Single_Cluster_Rate = ...
    aggregate_folds(double(SELECTED_C == 1))*100;

Valid_Dep_Rate = aggregate_folds( ...
    double(isfinite(DEPENDENCE_REDUCTION)))*100;

%% ================================================================
% 10. Detailed Result Table
%% ================================================================

num_rows = num_settings*num_methods;

SettingID = zeros(num_rows, 1);

Scenario = strings(num_rows, 1);
Description = strings(num_rows, 1);

Parameter = nan(num_rows, 1);

Copies = nan(num_rows, 1);
Noise = nan(num_rows, 1);
Direction = nan(num_rows, 1);

Method = strings(num_rows, 1);

Accuracy = nan(num_rows, 1);
Accuracy_SD = nan(num_rows, 1);

BalancedAccuracy = nan(num_rows, 1);
BalancedAccuracy_SD = nan(num_rows, 1);

MacroF1 = nan(num_rows, 1);

BrierScore = nan(num_rows, 1);
Brier_SD = nan(num_rows, 1);

CalibrationError = nan(num_rows, 1);
Confidence = nan(num_rows, 1);

SelectedC = nan(num_rows, 1);
SelectedC_SD = nan(num_rows, 1);

CompressionRatio = nan(num_rows, 1);

RedundantRecall = nan(num_rows, 1);
RedundantPrecision = nan(num_rows, 1);
RedundantF1 = nan(num_rows, 1);

FalseMergeRate = nan(num_rows, 1);
TargetMergeRate = nan(num_rows, 1);

MarginalKendall = nan(num_rows, 1);
ConditionalKendall = nan(num_rows, 1);
TargetNMI = nan(num_rows, 1);
TopologySimilarity = nan(num_rows, 1);

PreDependence = nan(num_rows, 1);
PostDependence = nan(num_rows, 1);

PreInterDependence = nan(num_rows, 1);
PostInterDependence = nan(num_rows, 1);

DependenceReduction = nan(num_rows, 1);

SingleClusterRate = nan(num_rows, 1);
ValidDependenceRate = nan(num_rows, 1);

Runtime = nan(num_rows, 1);

WeightTime = nan(num_rows, 1);
TopologyTime = nan(num_rows, 1);
SelectionTime = nan(num_rows, 1);
RefitTime = nan(num_rows, 1);

row = 0;

for s = 1:num_settings

    for m = 1:num_methods

        row = row+1;

        SettingID(row) = s;

        Scenario(row) = settings(s).scenario;

        Description(row) = settings(s).description;

        Parameter(row) = settings(s).parameter;

        Copies(row) = settings(s).copies;
        Noise(row) = settings(s).noise;
        Direction(row) = settings(s).direction;

        Method(row) = method_names{m};

        Accuracy(row) = Mean_ACC(s,m);
        Accuracy_SD(row) = Std_ACC(s,m);

        BalancedAccuracy(row) = Mean_BA(s,m);
        BalancedAccuracy_SD(row) = Std_BA(s,m);

        MacroF1(row) = Mean_F1(s,m);

        BrierScore(row) = Mean_Brier(s,m);
        Brier_SD(row) = Std_Brier(s,m);

        CalibrationError(row) = Mean_ECE(s,m);
        Confidence(row) = Mean_Confidence(s,m);

        SelectedC(row) = Mean_C(s,m);
        SelectedC_SD(row) = Std_C(s,m);

        CompressionRatio(row) = Mean_Compression(s,m);

        RedundantRecall(row) = Mean_RedRecall(s,m);

        RedundantPrecision(row) = Mean_RedPrecision(s,m);

        RedundantF1(row) = Mean_RedF1(s,m);

        FalseMergeRate(row) = Mean_FalseMerge(s,m);

        TargetMergeRate(row) = Mean_TargetMerge(s,m);

        MarginalKendall(row) = Mean_MarginalKendall(s,m);

        ConditionalKendall(row) = ...
            Mean_ConditionalKendall(s,m);

        TargetNMI(row) = Mean_TargetNMI(s,m);

        TopologySimilarity(row) = Mean_TargetTopology(s,m);

        PreDependence(row) = Mean_PreDep(s,m);

        PostDependence(row) = Mean_PostDep(s,m);

        PreInterDependence(row) = Mean_PreInterDep(s,m);

        PostInterDependence(row) = Mean_PostInterDep(s,m);

        DependenceReduction(row) = Mean_DepReduction(s,m);

        SingleClusterRate(row) = Single_Cluster_Rate(s,m);

        ValidDependenceRate(row) = Valid_Dep_Rate(s,m);

        Runtime(row) = Mean_Time(s,m);

        WeightTime(row) = Mean_WeightTime(s,m);

        TopologyTime(row) = Mean_TopologyTime(s,m);

        SelectionTime(row) = Mean_SelectionTime(s,m);

        RefitTime(row) = Mean_RefitTime(s,m);

    end

end

Results = table( ...
    SettingID, Scenario, Description, ...
    Parameter, Copies, Noise, Direction, Method, ...
    Accuracy, Accuracy_SD, ...
    BalancedAccuracy, BalancedAccuracy_SD, MacroF1, ...
    BrierScore, Brier_SD, ...
    CalibrationError, Confidence, ...
    SelectedC, SelectedC_SD, CompressionRatio, ...
    RedundantRecall, RedundantPrecision, RedundantF1, ...
    FalseMergeRate, TargetMergeRate, ...
    MarginalKendall, ConditionalKendall, ...
    TargetNMI, TopologySimilarity, ...
    PreDependence, PostDependence, ...
    PreInterDependence, PostInterDependence, ...
    DependenceReduction, ...
    SingleClusterRate, ValidDependenceRate, ...
    Runtime, WeightTime, TopologyTime, ...
    SelectionTime, RefitTime);

%% ================================================================
% 11. Scenario-Level Summaries
%% ================================================================

scenario_names = {'A', 'B', 'C', 'D'};

scenario_full_names = {
    'Genuine redundancy'
    'Class-induced dependence'
    'Nonlinear dependence'
    'Complementary information'
};

ScenarioSummary = table();

for sc = 1:4

    idx = strcmp({settings.scenario}, ...
        scenario_names{sc});

    if ~any(idx)
        continue;
    end

    %% Equal weighting across settings within each scenario

    T = table( ...
        repmat(string(scenario_names{sc}), num_methods, 1), ...
        repmat(string(scenario_full_names{sc}), num_methods, 1), ...
        string(method_names), ...
        mean(Mean_ACC(idx,:), 1, 'omitnan').', ...
        mean(Mean_BA(idx,:), 1, 'omitnan').', ...
        mean(Mean_Brier(idx,:), 1, 'omitnan').', ...
        mean(Mean_ECE(idx,:), 1, 'omitnan').', ...
        mean(Mean_Compression(idx,:), 1, 'omitnan').', ...
        mean(Mean_RedRecall(idx,:), 1, 'omitnan').', ...
        mean(Mean_RedPrecision(idx,:), 1, 'omitnan').', ...
        mean(Mean_FalseMerge(idx,:), 1, 'omitnan').', ...
        mean(Mean_TargetMerge(idx,:), 1, 'omitnan').', ...
        mean(Mean_DepReduction(idx,:), 1, 'omitnan').', ...
        mean(Mean_Time(idx,:), 1, 'omitnan').', ...
        'VariableNames', {
        'Scenario'
        'Description'
        'Method'
        'Accuracy'
        'BalancedAccuracy'
        'Brier'
        'ECE'
        'Compression'
        'RedundantRecall'
        'RedundantPrecision'
        'FalseMergeRate'
        'TargetMergeRate'
        'DependenceReduction'
        'Runtime_ms'
        });

    ScenarioSummary = [ScenarioSummary; T];

end

%% ================================================================
% 12. Statistical Tests
%
% Independent simulation runs are the statistical blocks.
% Outer folds are NOT treated as independent observations.
%
% Settings within a scenario share simulation seeds, so they
% are averaged within each run before scenario-level testing.
%% ================================================================

StatisticalTests = table();

GlobalTests = table();

for sc = 1:4

    idx = strcmp({settings.scenario}, ...
        scenario_names{sc});

    if ~any(idx)
        continue;
    end

    A = reshape( ...
        mean(RUN_ACC(idx,:,:), 1), ...
        num_methods, num_runs).'*100;

    B = reshape( ...
        mean(RUN_BRIER(idx,:,:), 1), ...
        num_methods, num_runs).';

    if num_runs >= 2

        p_acc = friedman(A, 1, 'off');

        p_brier = friedman(B, 1, 'off');

    else

        p_acc = NaN;
        p_brier = NaN;

    end

    GT = table( ...
        repmat(string(scenario_names{sc}), 2, 1), ...
        ["Accuracy"; "Brier Score"], ...
        [p_acc; p_brier], ...
        'VariableNames', {
        'Scenario'
        'Metric'
        'Friedman_p'
        });

    GlobalTests = [GlobalTests; GT];

    %% Planned comparisons:
    % Full D-S versus each AH-CWEC variant
    % Kendall versus conditional Kendall
    % Kendall versus MI

    pairs = [
        1, 2;
        1, 3;
        1, 4;
        2, 3;
        2, 4
    ];

    T_acc = paired_tests( ...
        A, pairs, method_names, true);

    T_brier = paired_tests( ...
        B, pairs, method_names, false);

    T_acc = addvars(T_acc, ...
        repmat(string(scenario_names{sc}), ...
        height(T_acc), 1), ...
        repmat("Accuracy", height(T_acc), 1), ...
        'Before', 1, ...
        'NewVariableNames', {'Scenario', 'Metric'});

    T_brier = addvars(T_brier, ...
        repmat(string(scenario_names{sc}), ...
        height(T_brier), 1), ...
        repmat("Brier Score", height(T_brier), 1), ...
        'Before', 1, ...
        'NewVariableNames', {'Scenario', 'Metric'});

    StatisticalTests = [
        StatisticalTests
        T_acc
        T_brier
    ];

end

% An additional correction across the complete family of
% planned pairwise comparisons.

StatisticalTests.Holm_Global = ...
    holm_adjust(StatisticalTests.RawP);

StatisticalTests.GlobalSignificant = ...
    StatisticalTests.Holm_Global < 0.05;

%% ================================================================
% 13. Complementarity Verification Table
%% ================================================================

idx_D = find(strcmp({settings.scenario}, 'D'));

ComplementarityTable = table();

for i = 1:numel(idx_D)

    s = idx_D(i);

    joint = 100*ORACLE_JOINT_ACC(s,:);

    single1 = 100*ORACLE_SINGLE1_ACC(s,:);

    single2 = 100*ORACLE_SINGLE2_ACC(s,:);

    gain = joint-max(single1, single2);

    T = table( ...
        settings(s).parameter, ...
        mean(single1, 'omitnan'), ...
        mean(single2, 'omitnan'), ...
        mean(joint, 'omitnan'), ...
        mean(gain, 'omitnan'), ...
        std(gain, 0, 'omitnan'), ...
        'VariableNames', {
        'SharedNoise'
        'SingleFeature1_ACC'
        'SingleFeature2_ACC'
        'JointClassifier_ACC'
        'JointGain_pp'
        'JointGain_SD'
        });

    ComplementarityTable = ...
        [ComplementarityTable; T];

end

%% ================================================================
% 14. Validation Audit Table
%% ================================================================

AuditTable = table();

for s = 1:num_settings

    for m = 1:num_methods

        for run = 1:num_runs

            for fold = 1:outer_folds

                v = all_validation_records{s,m,run,fold};

                inner_eval_count = 0;

                if v.used

                    inner_eval_count = ...
                        sum(cellfun(@numel, ...
                        v.eval_indices));

                end

                T = table( ...
                    s, ...
                    string(settings(s).scenario), ...
                    string(method_names{m}), ...
                    run, fold, ...
                    base_seed+run-1, ...
                    v.used, ...
                    VALIDATION_AUDIT(s,m,run,fold), ...
                    inner_eval_count, ...
                    SELECTED_C(s,m,run,fold), ...
                    100*ACC(s,m,run,fold), ...
                    'VariableNames', {
                    'Setting'
                    'Scenario'
                    'Method'
                    'Run'
                    'Fold'
                    'SimulationSeed'
                    'NestedUsed'
                    'IndexAuditPassed'
                    'InnerEvaluationSamples'
                    'SelectedClusters'
                    'TestAccuracy'
                    });

                AuditTable = [AuditTable; T];

            end

        end

    end

end

%% ================================================================
% 15. Export Excel Results
%% ================================================================

if isfile(excel_file)
    delete(excel_file);
end

writetable(Results, excel_file, ...
    'Sheet', 'All Results');

writetable(ScenarioSummary, excel_file, ...
    'Sheet', 'Scenario Summary');

writetable(GlobalTests, excel_file, ...
    'Sheet', 'Global Tests');

writetable(StatisticalTests, excel_file, ...
    'Sheet', 'Statistical Tests');

writetable(AuditTable, excel_file, ...
    'Sheet', 'Validation Audit');

if ~isempty(ComplementarityTable)

    writetable(ComplementarityTable, excel_file, ...
        'Sheet', 'Complementarity Check');

end

%% Separate scenario worksheets

for sc = 1:4

    idx = Results.Scenario == ...
        string(scenario_names{sc});

    if any(idx)

        writetable(Results(idx,:), excel_file, ...
            'Sheet', ['Scenario ' scenario_names{sc}]);

    end

end

%% Export paired run-level results

RunTable = table();

for s = 1:num_settings

    for m = 1:num_methods

        T = table( ...
            repmat(s, num_runs, 1), ...
            repmat(string(settings(s).scenario), num_runs, 1), ...
            repmat(settings(s).parameter, num_runs, 1), ...
            repmat(string(method_names{m}), num_runs, 1), ...
            (1:num_runs).', ...
            reshape(RUN_ACC(s,m,:), [], 1)*100, ...
            reshape(RUN_BA(s,m,:), [], 1)*100, ...
            reshape(RUN_F1(s,m,:), [], 1)*100, ...
            reshape(RUN_BRIER(s,m,:), [], 1), ...
            reshape(RUN_ECE(s,m,:), [], 1)*100, ...
            'VariableNames', {
            'Setting'
            'Scenario'
            'Parameter'
            'Method'
            'Run'
            'Accuracy'
            'BalancedAccuracy'
            'MacroF1'
            'Brier'
            'ECE'
            });

        RunTable = [RunTable; T];

    end

end

writetable(RunTable, excel_file, ...
    'Sheet', 'Run Results');

%% Reproducibility information

Reproducibility = table( ...
    [
    "Runs"
    "Samples"
    "Outer folds"
    "Inner folds"
    "Reliability folds"
    "Base seed"
    "MI bins"
    "ECE bins"
    "Coarse search anchors"
    "Fine search radius"
    "Maximum inner evaluation samples"
    "Reliability indicator"
    "Discriminability indicator"
    "Linkage"
    "BPA generation"
    "Combination rule"
    "Default AH-CWEC implementation"
    "Alternative topology implementation"
    "W4 consistency check enabled"
    "Runtime scope"
    "Unavailable timing components"
    ], ...
    [
    string(num_runs)
    string(num_samples)
    string(outer_folds)
    string(opts.inner_folds)
    string(opts.reliability_folds)
    string(base_seed)
    string(opts.mi_bins)
    string(opts.ece_bins)
    string(opts.num_coarse_steps)
    string(opts.fine_radius)
    string(opts.max_eval_samples)
    "OOF Balanced Accuracy"
    "Mutual Information"
    "Average"
    "Gaussian_BPA"
    "Dempster"
    "ClusterCompress_Nested_Weight (W4; exact Kendall)"
    "Local W4 with conditional Kendall or NMI topology"
    string(check_original_W4)
    "Common Gaussian/BPA + method fit + test processing; excludes diagnostic checks"
    "NaN if final core does not expose stage-specific timing"
    ], ...
    'VariableNames', {'Setting', 'Value'});

writetable(Reproducibility, excel_file, ...
    'Sheet', 'Reproducibility');

%% ================================================================
% 16. Save Complete Raw Results
%% ================================================================

save(mat_file, ...
    'settings', ...
    'method_names', 'topology_modes', ...
    'num_runs', 'num_samples', 'outer_folds', ...
    'base_seed', 'opts', ...
    'ACC', 'BALANCED_ACC', 'MACRO_F1', ...
    'BRIER', 'ECE', 'CONFIDENCE', ...
    'TIME', ...
    'SELECTED_C', 'COMPRESSION', ...
    'INNER_ACC', ...
    'REDUNDANT_RECALL', ...
    'REDUNDANT_PRECISION', 'REDUNDANT_F1', ...
    'FALSE_MERGE_RATE', 'TARGET_PAIR_MERGED', ...
    'TARGET_MARGINAL_KENDALL', ...
    'TARGET_CONDITIONAL_KENDALL', ...
    'TARGET_NMI', 'TARGET_TOPOLOGY_SIMILARITY', ...
    'PRE_DEPENDENCE', 'POST_DEPENDENCE', ...
    'PRE_INTERCLUSTER_DEPENDENCE', ...
    'POST_INTERCLUSTER_DEPENDENCE', ...
    'DEPENDENCE_REDUCTION', ...
    'WEIGHT_TIME', 'TOPOLOGY_TIME', ...
    'SELECTION_TIME', 'REFIT_TIME', ...
    'VALIDATION_AUDIT', ...
    'RUN_ACC', 'RUN_BA', 'RUN_F1', ...
    'RUN_BRIER', 'RUN_ECE', ...
    'ORACLE_JOINT_ACC', ...
    'ORACLE_SINGLE1_ACC', 'ORACLE_SINGLE2_ACC', ...
    'all_cluster_ids', ...
    'all_feature_weights', ...
    'all_validation_records', ...
    'all_predictions', 'all_probabilities', ...
    'all_true_labels', 'all_fold_assignments', ...
    'all_ground_truth', 'all_feature_data', ...
    'Results', 'ScenarioSummary', ...
    'StatisticalTests', 'GlobalTests', ...
    'ComplementarityTable', ...
    'AuditTable', 'Reproducibility', ...
    '-v7.3');

%% ================================================================
% 17. Publication-Ready Figures
%
% Times New Roman.
% No internal titles.
% Vector PDF output.
%% ================================================================

%% 17.1 Scenario A: Genuine Redundancy
%
% Representative case:
% Positive copies with noise sigma = 0.2.
%
% All remaining configurations are reported in Excel and MAT.

idx_A0 = find( ...
    strcmp({settings.scenario}, 'A') & ...
    [settings.copies] == 0, 1);

idx_A = find( ...
    strcmp({settings.scenario}, 'A') & ...
    [settings.copies] > 0 & ...
    abs([settings.noise]-0.2) < 1e-10 & ...
    [settings.direction] == 1);

if ~isempty(idx_A0) && ~isempty(idx_A)

    idx_A = [idx_A0, idx_A];

    x = [settings(idx_A).copies];

    [x, order] = sort(x);

    idx_A = idx_A(order);

    fig = figure('Color', 'w', ...
        'Position', [100, 100, 1050, 820]);

    tl = tiledlayout(fig, 2, 2, ...
        'TileSpacing', 'compact', ...
        'Padding', 'compact');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_ACC(idx_A,:), ...
        colors, markers, ...
        'Number of Redundant Copies', 'Accuracy (%)');

    legend(ax, method_names, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_Brier(idx_A,:), ...
        colors, markers, ...
        'Number of Redundant Copies', 'Brier Score');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_Compression(idx_A,:), ...
        colors, markers, ...
        'Number of Redundant Copies', 'Compression Ratio (%)');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_RedRecall(idx_A,:), ...
        colors, markers, ...
        'Number of Redundant Copies', ...
        'Redundant Pair Recall (%)');

    exportgraphics(fig, pdf_A, ...
        'ContentType', 'vector');

end

%% 17.2 Scenario B: Class-induced Dependence

idx_B = find(strcmp({settings.scenario}, 'B'));

if ~isempty(idx_B)

    x = [settings(idx_B).parameter];

    fig = figure('Color', 'w', ...
        'Position', [100, 100, 1050, 820]);

    tl = tiledlayout(fig, 2, 2, ...
        'TileSpacing', 'compact', ...
        'Padding', 'compact');

    ax = nexttile(tl);

    hold(ax, 'on');

    plot(ax, x, Mean_MarginalKendall(idx_B,1), ...
        '-o', 'Color', colors(2,:), ...
        'LineWidth', 1.6);

    plot(ax, x, Mean_ConditionalKendall(idx_B,1), ...
        '-s', 'Color', colors(3,:), ...
        'LineWidth', 1.6);

    plot(ax, x, Mean_TargetNMI(idx_B,1), ...
        '-^', 'Color', colors(4,:), ...
        'LineWidth', 1.6);

    xlabel(ax, 'Class Separation');

    ylabel(ax, 'Feature Dependence');

    legend(ax, ...
        {'Marginal Kendall', ...
         'Conditional Kendall', ...
         'Normalized MI'}, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    format_axes(ax);

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_ACC(idx_B,:), ...
        colors, markers, ...
        'Class Separation', 'Accuracy (%)');

    legend(ax, method_names, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_Brier(idx_B,:), ...
        colors, markers, ...
        'Class Separation', 'Brier Score');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_TargetMerge(idx_B,:), ...
        colors, markers, ...
        'Class Separation', ...
        'Conditionally Independent Pair Merge (%)');

    exportgraphics(fig, pdf_B, ...
        'ContentType', 'vector');

end

%% 17.3 Scenario C: Nonlinear Dependence

idx_C = find(strcmp({settings.scenario}, 'C'));

if ~isempty(idx_C)

    x = [settings(idx_C).parameter];

    fig = figure('Color', 'w', ...
        'Position', [100, 100, 1050, 820]);

    tl = tiledlayout(fig, 2, 2, ...
        'TileSpacing', 'compact', ...
        'Padding', 'compact');

    ax = nexttile(tl);

    hold(ax, 'on');

    plot(ax, x, Mean_MarginalKendall(idx_C,1), ...
        '-o', 'Color', colors(2,:), ...
        'LineWidth', 1.6);

    plot(ax, x, Mean_ConditionalKendall(idx_C,1), ...
        '-s', 'Color', colors(3,:), ...
        'LineWidth', 1.6);

    plot(ax, x, Mean_TargetNMI(idx_C,1), ...
        '-^', 'Color', colors(4,:), ...
        'LineWidth', 1.6);

    xlabel(ax, 'Nonlinearity Parameter');

    ylabel(ax, 'Feature Dependence');

    legend(ax, ...
        {'Marginal Kendall', ...
         'Conditional Kendall', ...
         'Normalized MI'}, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    format_axes(ax);

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_ACC(idx_C,:), ...
        colors, markers, ...
        'Nonlinearity Parameter', 'Accuracy (%)');

    legend(ax, method_names, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_Brier(idx_C,:), ...
        colors, markers, ...
        'Nonlinearity Parameter', 'Brier Score');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_TargetMerge(idx_C,:), ...
        colors, markers, ...
        'Nonlinearity Parameter', ...
        'Dependent Pair Merge (%)');

    exportgraphics(fig, pdf_C, ...
        'ContentType', 'vector');

end

%% 17.4 Scenario D: Complementary Information

if ~isempty(idx_D)

    x = [settings(idx_D).parameter];

    fig = figure('Color', 'w', ...
        'Position', [100, 100, 1050, 820]);

    tl = tiledlayout(fig, 2, 2, ...
        'TileSpacing', 'compact', ...
        'Padding', 'compact');

    ax = nexttile(tl);

    hold(ax, 'on');

    plot(ax, x, ...
        ComplementarityTable.SingleFeature1_ACC, ...
        '-o', 'Color', colors(2,:), ...
        'LineWidth', 1.5);

    plot(ax, x, ...
        ComplementarityTable.SingleFeature2_ACC, ...
        '-s', 'Color', colors(3,:), ...
        'LineWidth', 1.5);

    plot(ax, x, ...
        ComplementarityTable.JointClassifier_ACC, ...
        '-d', 'Color', colors(4,:), ...
        'LineWidth', 1.5);

    xlabel(ax, 'Shared Noise Strength');

    ylabel(ax, 'Diagnostic Accuracy (%)');

    legend(ax, ...
        {'Feature 1', 'Feature 2', 'Joint Classifier'}, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    format_axes(ax);

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_ACC(idx_D,:), ...
        colors, markers, ...
        'Shared Noise Strength', 'Accuracy (%)');

    legend(ax, method_names, ...
        'Location', 'best', ...
        'FontName', 'Times New Roman');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_Brier(idx_D,:), ...
        colors, markers, ...
        'Shared Noise Strength', 'Brier Score');

    ax = nexttile(tl);

    draw_curves(ax, x, Mean_TargetMerge(idx_D,:), ...
        colors, markers, ...
        'Shared Noise Strength', ...
        'Complementary Pair Merge (%)');

    exportgraphics(fig, pdf_D, ...
        'ContentType', 'vector');

end

%% ================================================================
% 18. Overall Summary Figure
%
% Equal weighting of settings within each scenario.
%% ================================================================

Summary_ACC = nan(4, num_methods);

Summary_Brier = nan(4, num_methods);

Summary_ECE = nan(4, num_methods);

Summary_Compression = nan(4, num_methods);

for sc = 1:4

    idx = strcmp({settings.scenario}, ...
        scenario_names{sc});

    if any(idx)

        Summary_ACC(sc,:) = ...
            mean(Mean_ACC(idx,:), 1, 'omitnan');

        Summary_Brier(sc,:) = ...
            mean(Mean_Brier(idx,:), 1, 'omitnan');

        Summary_ECE(sc,:) = ...
            mean(Mean_ECE(idx,:), 1, 'omitnan');

        Summary_Compression(sc,:) = ...
            mean(Mean_Compression(idx,:), 1, 'omitnan');

    end

end

fig = figure('Color', 'w', ...
    'Position', [100, 100, 1050, 800]);

tl = tiledlayout(fig, 2, 2, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_ACC, ...
    scenario_names, colors, 'Accuracy (%)');

legend(ax, method_names, ...
    'Location', 'best', ...
    'FontName', 'Times New Roman');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_Brier, ...
    scenario_names, colors, 'Brier Score');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_ECE, ...
    scenario_names, colors, 'ECE (%)');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_Compression, ...
    scenario_names, colors, 'Compression Ratio (%)');

exportgraphics(fig, pdf_summary, ...
    'ContentType', 'vector');

%% ================================================================
% 19. Residual Conditional Dependence Figure
%
% Only folds with at least two valid output sources are used.
% Undefined values are retained as NaN, not replaced with zero.
%% ================================================================

Summary_PreInter = nan(4, num_methods);

Summary_PostInter = nan(4, num_methods);

Summary_Valid = nan(4, num_methods);

for sc = 1:4

    idx = strcmp({settings.scenario}, ...
        scenario_names{sc});

    if any(idx)

        Summary_PreInter(sc,:) = ...
            mean(Mean_PreInterDep(idx,:), 1, 'omitnan');

        Summary_PostInter(sc,:) = ...
            mean(Mean_PostInterDep(idx,:), 1, 'omitnan');

        Summary_Valid(sc,:) = ...
            mean(Valid_Dep_Rate(idx,:), 1, 'omitnan');

    end

end

fig = figure('Color', 'w', ...
    'Position', [100, 100, 1100, 780]);

tl = tiledlayout(fig, 2, 2, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_PreInter, ...
    scenario_names, colors, ...
    'Pre-compression Intercluster Association');

legend(ax, method_names, ...
    'Location', 'best', ...
    'FontName', 'Times New Roman');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_PostInter, ...
    scenario_names, colors, ...
    'Post-compression Intercluster Association');

ax = nexttile(tl);

draw_grouped_bars(ax, ...
    Summary_PreInter-Summary_PostInter, ...
    scenario_names, colors, ...
    'Association Reduction');

hold(ax, 'on');
yline(ax, 0, 'k--');

ax = nexttile(tl);

draw_grouped_bars(ax, Summary_Valid, ...
    scenario_names, colors, ...
    'Valid Diagnostic Folds (%)');

exportgraphics(fig, pdf_dependence, ...
    'ContentType', 'vector');

%% ================================================================
% 20. Final Console Summary
%% ================================================================

fprintf('\n\n============================================================\n');
fprintf('EXPERIMENT C: FINAL SUMMARY\n');
fprintf('============================================================\n');

disp(ScenarioSummary);

fprintf('\nGlobal statistical tests:\n');

disp(GlobalTests);

fprintf('\nPlanned pairwise comparisons:\n');

disp(StatisticalTests);

if ~isempty(ComplementarityTable)

    fprintf('\nComplementarity verification:\n');

    disp(ComplementarityTable);

end

fprintf('\nValidation audits passed: %d/%d\n', ...
    sum(VALIDATION_AUDIT(:)), ...
    numel(VALIDATION_AUDIT));

fprintf('\nResults saved to:\n%s\n%s\n', ...
    excel_file, mat_file);

fprintf('\nPDF output directory:\n%s\n', parent_dir);

fprintf('\nExperiment completed successfully.\n');

fprintf('============================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Construct Simulation Setting

function S = make_setting( ...
    scenario, description, ...
    parameter, copies, noise, direction)

    S = struct();

    S.scenario = scenario;
    S.description = description;

    S.parameter = parameter;

    S.copies = copies;
    S.noise = noise;
    S.direction = direction;

end


%% ================================================================
% 2. Controlled Simulation Data Generation
%% ================================================================

function [X, y, truth] = ...
    generate_simulation_data(S, N)

    switch S.scenario

        %% ========================================================
        % Scenario A: Genuine redundancy
        %
        % X1, X2, X3 are conditionally independent base features.
        %
        % Redundant copies are generated from X1:
        %
        % X_copy = direction*X1 + sigma*epsilon.
        %
        % Hence Y -> X1 -> X_copy.
        %% ========================================================

        case 'A'

            K = 3;

            y = balanced_labels(N, K);

            class_center = [-1.2; 0; 1.2];

            mu = class_center(y);

            X_base = [
                mu+0.9*randn(N,1), ...
                0.8*mu+1.0*randn(N,1), ...
                1.1*mu+1.1*randn(N,1)
            ];

            % Generate the maximum copy-noise bank first
            % to preserve paired conditions across settings.

            E = randn(N,8);

            if S.copies > 0

                X_copy = ...
                    S.direction*X_base(:,1) + ...
                    S.noise*E(:,1:S.copies);

                X = [X_base, X_copy];

                % X1 and all its copies belong to one known
                % redundant group.

                group = [
                    1
                    2
                    3
                    ones(S.copies,1)
                ];

                truth.target_pair = [1,4];

            else

                X = X_base;

                group = (1:3).';

                truth.target_pair = [];

            end

            truth.redundant_pairs = ...
                group == group.';

            truth.redundant_pairs( ...
                1:size(X,2)+1:end) = false;

            truth.protected_pairs = ...
                ~truth.redundant_pairs;

            truth.protected_pairs( ...
                1:size(X,2)+1:end) = false;

            truth.group = group;

        %% ========================================================
        % Scenario B: Class-induced dependence
        %
        % Xj = delta*mu_Y + epsilon_j.
        %
        % The epsilon_j are mutually independent.
        %
        % Therefore:
        % Xj independent of Xk conditional on Y.
        %
        % Marginal correlations increase with class separation.
        %% ========================================================

        case 'B'

            K = 3;

            y = balanced_labels(N, K);

            delta = S.parameter;

            centers = [-1;0;1];

            mu = centers(y);

            E = randn(N,4);

            X = delta*mu+E;

            d = size(X,2);

            truth.target_pair = [1,2];

            truth.redundant_pairs = false(d);

            truth.protected_pairs = ~eye(d);

            truth.group = (1:d).';

        %% ========================================================
        % Scenario C: Nonlinear dependence
        %
        % U is a latent variable whose magnitude contains
        % information about the class.
        %
        % X1 = U
        % X2 = (1-lambda)*U + lambda*standardized(U^2)
        %      + independent noise.
        %
        % X2 contains no additional class information
        % conditional on X1 under this generating mechanism.
        %% ========================================================

        case 'C'

            K = 2;

            y = balanced_labels(N, K);

            lambda = S.parameter;

            scale = [0.7;1.6];

            U = scale(y).*randn(N,1);

            E = randn(N,1);

            % Population moments under balanced classes.
            % These are known simulation constants, not
            % statistics estimated from the evaluation set.

            EU2 = mean(scale.^2);

            EU4 = 3*mean(scale.^4);

            stdU = sqrt(EU2);

            stdU2 = sqrt(EU4-EU2^2);

            U_standard = U/stdU;

            U2_standard = (U.^2-EU2)/stdU2;

            X1 = U;

            X2 = ...
                (1-lambda)*U_standard + ...
                lambda*U2_standard + 0.15*E;

            class_center = [-0.7;0.7];

            X3 = class_center(y)+randn(N,1);

            X4 = 0.5*class_center(y)+randn(N,1);

            X = [X1,X2,X3,X4];

            group = [1;1;2;3];

            truth.target_pair = [1,2];

            truth.redundant_pairs = ...
                group == group.';

            truth.redundant_pairs(1:5:end) = false;

            truth.protected_pairs = ...
                ~truth.redundant_pairs;

            truth.protected_pairs(1:5:end) = false;

            truth.group = group;

        %% ========================================================
        % Scenario D: Correlated complementary information
        %
        % Four classes correspond to two binary attributes:
        %
        % Class 1: (-1,-1)
        % Class 2: (-1,+1)
        % Class 3: (+1,-1)
        % Class 4: (+1,+1)
        %
        % X1 primarily supports the first attribute.
        % X2 primarily supports the second attribute.
        %
        % Shared nuisance noise induces positive dependence.
        %
        % Both features are required to distinguish all
        % four classes reliably.
        %% ========================================================

        case 'D'

            K = 4;

            y = balanced_labels(N, K);

            gamma = S.parameter;

            class_code = [
                -1,-1
                -1, 1
                 1,-1
                 1, 1
            ];

            A = class_code(y,1);

            B = class_code(y,2);

            U = randn(N,1);

            E = randn(N,2);

            X1 = 1.3*A + gamma*U + 0.45*E(:,1);

            X2 = 1.3*B + gamma*U + 0.45*E(:,2);

            X = [X1,X2];

            % The target pair is dependent through shared noise
            % but it is not defined as a redundant pair.

            truth.target_pair = [1,2];

            truth.redundant_pairs = false(2);

            truth.protected_pairs = [
                false,true
                true,false
            ];

            truth.group = [1;2];

        otherwise

            error('Unknown simulation scenario.');

    end

    assert(all(isfinite(X(:))), ...
        'Invalid generated features.');

    truth.K = K;

    truth.num_features = size(X,2);

end


%% 3. Generate Approximately Balanced Labels

function y = balanced_labels(N, K)

    y = repmat((1:K).', ceil(N/K), 1);

    y = y(1:N);

    y = y(randperm(N));

    y = y(:);

end


%% ================================================================
% 4. Train Final AH-CWEC W4 with Alternative Topology
%
% All variants use identical:
%   OOF Balanced Accuracy
%   MI discriminability
%   Average linkage
%   Coarse-to-fine candidate evaluation
%   Nested model selection
%% ================================================================

function model = adapt_final_W4(core,R,N,d,K,opts)
% Bridge final library diagnostics to the experiment's original schema.
% Missing required diagnostic fields are errors, not silently fabricated.
    v0 = core.validation;
    L = opts.inner_folds;
    assert(v0.used,'The final W4 model did not use nested validation.');
    model = core;
    model.c = core.selected_c;
    model.K = K;
    model.cluster_id = core.cluster_id(:);
    model.base_w = core.base_w(:);
    assert(numel(model.cluster_id)==d && numel(model.base_w)==d);
    assert(model.c==numel(model.members) && model.c==numel(model.cluster_w));
    for q = 1:model.c
        assert(isequal(sort(model.members{q}(:)),find(model.cluster_id==q)), ...
            'Final W4 cluster labels and members do not agree.');
    end
    model.similarity = R;
    model.inner_val_accuracy = core.inner_val_accuracy;
    model.outer_train_size = N;
    v = v0;
    v.train_indices = cell(L,1);
    v.val_indices = cell(L,1);
    v.eval_indices = cell(L,1);
    v.inner_base_w = cell(L,1);
    v.inner_oof_assignment = cell(L,1);
    tr0 = required_field(v0,{'inner_train_indices','train_indices'});
    va0 = required_field(v0,{'inner_val_indices','val_indices'});
    ev0 = required_field(v0,{'eval_indices'});
    if isfield(v0,'inner_weight_diagnostics')
        diagnostics = v0.inner_weight_diagnostics;
    else
        diagnostics = required_field(core,{'inner_weight_diagnostics'});
    end
    assert(numel(tr0)==L && numel(va0)==L && numel(ev0)==L && numel(diagnostics)==L);
    weight_times = nan(L+1,1);
    for l = 1:L
        v.train_indices{l} = index_vector(tr0{l},N);
        v.val_indices{l} = index_vector(va0{l},N);
        v.eval_indices{l} = index_vector(ev0{l},N);
        if iscell(diagnostics)
            w = diagnostics{l};
        else
            w = diagnostics(l);
        end
        a = required_field(w,{'base_w'});
        b = required_field(w,{'oof_assignment'});
        v.inner_base_w{l} = a(:);
        v.inner_oof_assignment{l} = b(:);
        weight_times(l) = optional_scalar(w,'weight_time');
    end
    wd = required_field(core,{'weight_diagnostics'});
    a = required_field(wd,{'oof_assignment'});
    model.final_oof_assignment = a(:);
    weight_times(L+1) = optional_scalar(wd,'weight_time');
    model.validation = v;
    model.weight_time = optional_scalar(core,'weight_time');
    if ~isfinite(model.weight_time) && all(isfinite(weight_times))
        model.weight_time = sum(weight_times);
    end
    model.topology_time = optional_scalar(core,'topology_time');
    model.selection_time = core.selection_time;
    model.refit_time = core.refit_time;
end

function value = required_field(S,names)
    for i = 1:numel(names)
        if isfield(S,names{i})
            value = S.(names{i});
            return;
        end
    end
    error('FinalW4:MissingDiagnostic', ...
        'Missing final W4 diagnostic field: %s. Check the final core version.', ...
        strjoin(names,' / '));
end

function x = index_vector(x,N)
    if islogical(x)
        assert(numel(x)==N,'Unexpected logical index length.');
        x = find(x);
    else
        x = x(:);
    end
end

function x = optional_scalar(S,name)
    x = NaN;
    if isfield(S,name) && isnumeric(S.(name)) && isscalar(S.(name))
        x = S.(name);
    end
end


function model = train_AHCWEC_W4( ...
    X, y, means, stds, K, topology, opts)

    y = y(:);

    [N,d] = size(X);

    old_rng = rng;

    cleanup = onCleanup(@() rng(old_rng));

    L = opts.inner_folds;

    class_counts = accumarray(y,1,[K,1]);

    assert(all(class_counts >= L), ...
        'Insufficient samples for inner CV.');

    rng(opts.inner_seed, 'twister');

    cv = cvpartition(y, 'KFold', L);

    V = struct();

    V.used = true;

    V.train_indices = cell(L,1);
    V.val_indices = cell(L,1);
    V.eval_indices = cell(L,1);

    V.inner_base_w = cell(L,1);

    V.inner_oof_assignment = cell(L,1);

    V.coarse_candidates = [];
    V.coarse_scores = [];

    V.fine_candidates = [];
    V.fine_scores = [];

    inner = cell(L,1);

    candidates = [];

    total_weight_time = 0;
    total_topology_time = 0;

    %% 4.1 Nested fitting

    t_selection = tic;

    for l = 1:L

        tr = find(training(cv,l));

        va = find(test(cv,l));

        assert(isempty(intersect(tr,va)), ...
            'Inner fitting/validation overlap.');

        Xtr = X(tr,:);
        ytr = y(tr);

        rng(opts.inner_seed+1000+l, 'twister');

        local_ev = stratified_subsample( ...
            y(va), opts.max_eval_samples);

        ev = va(local_ev);

        [mu,sigma] = estimate_gaussian(Xtr,ytr,K);

        %% Weighting Branch

        t_weight = tic;

        [w,alpha,Q,assignment] = ...
            compute_W4_weights( ...
                Xtr,ytr,K,opts, ...
                opts.reliability_seed+l);

        total_weight_time = ...
            total_weight_time+toc(t_weight);

        %% Topology Branch

        t_topology = tic;

        [Z,R] = build_topology_tree( ...
            Xtr,ytr,K,topology,opts.mi_bins);

        total_topology_time = ...
            total_topology_time+toc(t_topology);

        %% Independent validation BPAs

        B = generate_bpas(X(ev,:),mu,sigma,K);

        inner{l} = struct( ...
            'Z',Z, ...
            'R',R, ...
            'base_w',w, ...
            'CBPA',{B}, ...
            'y',y(ev), ...
            'alpha',alpha, ...
            'Q',Q);

        c0 = coarse_candidates( ...
            Z,d,opts.num_coarse_steps);

        candidates = [candidates;c0(:)];

        V.train_indices{l} = tr;
        V.val_indices{l} = va;
        V.eval_indices{l} = ev;

        V.inner_base_w{l} = w;

        V.inner_oof_assignment{l} = assignment;

    end

    %% 4.2 Coarse search

    candidates = unique([1;candidates;d]);

    scores = zeros(size(candidates));

    PPT = build_ppt(K);

    for i = 1:numel(candidates)

        scores(i) = evaluate_candidate( ...
            candidates(i),inner,d,K,PPT);

    end

    [best_c,~] = select_candidate( ...
        candidates,scores);

    %% 4.3 Fine search

    fine = (max(1,best_c-opts.fine_radius): ...
        min(d,best_c+opts.fine_radius)).';

    fine = setdiff(fine,candidates);

    fine_scores = zeros(size(fine));

    for i = 1:numel(fine)

        fine_scores(i) = evaluate_candidate( ...
            fine(i),inner,d,K,PPT);

    end

    [best_c,best_acc] = select_candidate( ...
        [candidates(:);fine(:)], ...
        [scores(:);fine_scores(:)]);

    V.coarse_candidates = candidates;
    V.coarse_scores = scores;

    V.fine_candidates = fine;
    V.fine_scores = fine_scores;

    V.selected_c = best_c;

    V.best_accuracy = best_acc;

    selection_time = toc(t_selection);

    %% 4.4 Final refit on complete outer training data

    t_refit = tic;

    t_weight = tic;

    [base_w,alpha,Q,assignment] = ...
        compute_W4_weights( ...
            X,y,K,opts,opts.reliability_seed);

    total_weight_time = ...
        total_weight_time+toc(t_weight);

    t_topology = tic;

    [Z_final,R_final] = build_topology_tree( ...
        X,y,K,topology,opts.mi_bins);

    total_topology_time = ...
        total_topology_time+toc(t_topology);

    cluster_id = cut_tree_exact(Z_final,d,best_c);

    model = build_cluster_model( ...
        cluster_id,base_w,K);

    model.selected_c = best_c;

    model.means = means;
    model.stds = stds;

    model.alpha_f = alpha;
    model.Q_f = Q;

    model.base_w = base_w;

    model.topology = topology;

    model.similarity = R_final;

    model.inner_val_accuracy = best_acc;

    model.final_oof_assignment = assignment;

    model.outer_train_size = N;

    model.validation = V;

    model.weight_time = total_weight_time;

    model.topology_time = total_topology_time;

    model.selection_time = selection_time;

    model.refit_time = toc(t_refit);

end


%% ================================================================
% 5. Final W4 Feature Weighting
%
% alpha = OOF Balanced Accuracy
% Q     = Mutual Information
%
% W = (alpha+epsilon1)*(Normalized_MI+epsilon1)
%% ================================================================

function [w,alpha,Q,assignment] = ...
    compute_W4_weights(X,y,K,opts,seed)

    [N,d] = size(X);

    y = y(:);

    counts = accumarray(y,1,[K,1]);

    L = min(opts.reliability_folds,min(counts));

    assert(L >= 2, ...
        'Insufficient samples for OOF reliability estimation.');

    old_rng = rng;

    cleanup = onCleanup(@() rng(old_rng));

    rng(seed,'twister');

    cv = cvpartition(y,'KFold',L);

    pred = zeros(N,d);

    assignment = zeros(N,1);

    %% Independent feature predictions

    for l = 1:L

        tr = training(cv,l);
        va = test(cv,l);

        assert(~any(tr & va), ...
            'OOF overlap detected.');

        [mu,sigma] = estimate_gaussian( ...
            X(tr,:),y(tr),K);

        pred(va,:) = predict_individual_features( ...
            X(va,:),mu,sigma,K);

        assignment(va) = l;

    end

    assert(all(assignment > 0), ...
        'Incomplete OOF prediction records.');

    %% OOF Balanced Accuracy

    correct = pred == y;

    Recall = zeros(K,d);

    for k = 1:K

        Recall(k,:) = ...
            mean(correct(y == k,:),1);

    end

    alpha = mean(Recall,1).';

    %% MI discriminability

    Q_raw = zeros(d,1);

    for f = 1:d

        Q_raw(f) = feature_label_mi( ...
            X(:,f),y,opts.mi_bins);

    end

    if max(Q_raw) > min(Q_raw)

        Q = (Q_raw-min(Q_raw))/ ...
            (max(Q_raw)-min(Q_raw));

    else

        Q = ones(d,1);

    end

    %% Joint feature weights

    w = (alpha+opts.epsilon1).* ...
        (Q+opts.epsilon1);

    assert(all(isfinite(w)) && all(w > 0), ...
        'Invalid W4 feature weights.');

end


%% ================================================================
% 6. Alternative Topology Measures
%% ================================================================

function [Z,R] = build_topology_tree( ...
    X,y,K,topology,mi_bins)

    d = size(X,2);

    switch topology

        case 'kendall'

            R = kendall_similarity(X);

        case 'conditional-kendall'

            R = conditional_kendall_similarity(X,y,K);

        case 'mi'

            R = normalized_mi_similarity(X,mi_bins);

        otherwise

            error('Unknown topology: %s',topology);

    end

    R = (R+R.')/2;

    R = max(0,min(1,R));

    R(1:d+1:end) = 1;

    D = 1-R;

    D(1:d+1:end) = 0;

    D = (D+D.')/2;

    if d == 1

        Z = zeros(0,3);

    else

        Z = linkage(squareform(D),'average');

    end

end


%% 6.1 Marginal Kendall Similarity

function R = kendall_similarity(X)

    d = size(X,2);

    if d == 1

        R = 1;
        return;

    end

    R = corr(X, ...
        'Type','Kendall', ...
        'Rows','pairwise');

    R(~isfinite(R)) = 0;

    R = abs(R);

    R = (R+R.')/2;

    R(1:d+1:end) = 1;

end


%% 6.2 Class-Conditional Kendall Similarity
%
% R_ij = sum_k p_k*abs(tau_ij | Y=k)
%
% Absolute correlations are averaged within classes.
% This prevents cancellation across classes.

function R = conditional_kendall_similarity(X,y,K)

    [N,d] = size(X);

    R = zeros(d,d);

    for k = 1:K

        idx = y == k;

        nk = sum(idx);

        if nk < 2
            continue;
        end

        Rk = kendall_similarity(X(idx,:));

        R = R+(nk/N)*Rk;

    end

    R = (R+R.')/2;

    R(1:d+1:end) = 1;

end


%% 6.3 Normalized Feature-Feature MI
%
% NMI(Xi,Xj) = I(Xi;Xj)/sqrt(H(Xi)*H(Xj)).
%
% All bin edges are estimated from current fitting data.
% Constant features receive zero off-diagonal similarity.

function R = normalized_mi_similarity(X,num_bins)

    [N,d] = size(X);

    B = zeros(N,d);

    H = zeros(d,1);

    for f = 1:d

        B(:,f) = equal_width_binning( ...
            X(:,f),num_bins);

        H(f) = discrete_entropy(B(:,f));

    end

    R = eye(d);

    for i = 1:d-1

        for j = i+1:d

            denominator = sqrt(H(i)*H(j));

            if denominator <= eps

                val = 0;

            else

                I = discrete_mutual_information( ...
                    B(:,i),B(:,j));

                val = I/denominator;

            end

            R(i,j) = max(0,min(1,val));

            R(j,i) = R(i,j);

        end

    end

end


%% ================================================================
% 7. MI Calculation
%% ================================================================

function I = feature_label_mi(x,y,num_bins)

    x = x(:);
    y = y(:);

    if max(x) == min(x)

        I = 0;
        return;

    end

    % Match the W4 implementation based on histc.

    edges = linspace( ...
        min(x)-eps,max(x)+eps,num_bins+1);

    [~,xb] = histc(x,edges);

    xb(xb == num_bins+1) = num_bins;

    assert(all(xb >= 1 & xb <= num_bins), ...
        'Invalid MI bin assignment.');

    I = discrete_mutual_information(xb,y);

end


function b = equal_width_binning(x,num_bins)

    x = x(:);

    xmin = min(x);
    xmax = max(x);

    if xmax == xmin

        b = ones(size(x));
        return;

    end

    b = floor( ...
        num_bins*(x-xmin)/(xmax-xmin))+1;

    b = max(1,min(num_bins,b));

end


function H = discrete_entropy(x)

    [~,~,idx] = unique(x(:));

    p = accumarray(idx,1);

    p = p/sum(p);

    H = -sum(p.*log2(p));

end


function I = discrete_mutual_information(x,y)

    [~,~,ix] = unique(x(:));

    [~,~,iy] = unique(y(:));

    Pxy = accumarray([ix,iy],1);

    Pxy = Pxy/sum(Pxy(:));

    Px = sum(Pxy,2);

    Py = sum(Pxy,1);

    Pind = Px*Py;

    valid = Pxy > 0 & Pind > 0;

    I = sum(Pxy(valid).* ...
        log2(Pxy(valid)./Pind(valid)));

    I = max(I,0);

end


%% ================================================================
% 8. Gaussian Model Fitting and Prediction
%% ================================================================

function [means,stds] = estimate_gaussian(X,y,K)

    d = size(X,2);

    means = zeros(K,d);
    stds = zeros(K,d);

    for k = 1:K

        Xk = X(y == k,:);

        assert(~isempty(Xk), ...
            'Missing class in fitting data.');

        means(k,:) = mean(Xk,1);

        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


function predictions = ...
    predict_individual_features(X,means,stds,K)

    [N,d] = size(X);

    predictions = ones(N,d);

    best_score = -inf(N,d);

    for k = 1:K

        mu = means(k,:);

        sigma = stds(k,:);

        log_pdf = ...
            -log(sigma)-0.5*log(2*pi) ...
            -0.5*((X-mu)./sigma).^2;

        better = log_pdf > best_score;

        predictions(better) = k;

        best_score(better) = log_pdf(better);

    end

end


function pred = gaussian_single_prediction(x,mu,sigma,K)

    pred = predict_individual_features( ...
        x,mu,sigma,K);

    pred = pred(:);

end


%% ================================================================
% 9. Generate Feature-Level BPAs
%% ================================================================

function B = generate_bpas(X,means,stds,K)

    [N,d] = size(X);

    nF = 2^K-1;

    B = cell(N,1);

    for i = 1:N

        CBPA = zeros(d,nF);

        for f = 1:d

            score = zeros(1,K);

            for k = 1:K

                score(k) = normpdf( ...
                    X(i,f),means(k,f),stds(k,f));

            end

            s = sum(score);

            if ~isfinite(s) || s <= 1e-12

                p = ones(1,K)/K;

            else

                p = score/s;

            end

            m = Gaussian_BPA(K,p);

            CBPA(f,:) = normalize_bba(m);

        end

        B{i} = CBPA;

    end

end


%% ================================================================
% 10. Coarse-to-Fine Cluster Selection
%% ================================================================

function candidates = coarse_candidates(Z,d,M)

    if d == 1

        candidates = 1;
        return;

    end

    Dmax = Z(end,3);

    thresholds = linspace(0,Dmax,M);

    thresholds = max(thresholds,1e-5);

    candidates = zeros(numel(thresholds),1);

    for i = 1:numel(thresholds)

        candidates(i) = ...
            d-sum(Z(:,3) <= thresholds(i));

    end

    candidates = unique([1;candidates;d]);

end


function score = evaluate_candidate(c,inner,d,K,PPT)

    L = numel(inner);

    fold_acc = zeros(L,1);

    for l = 1:L

        I = inner{l};

        id = cut_tree_exact(I.Z,d,c);

        model = build_cluster_model( ...
            id,I.base_w,K);

        n = numel(I.y);

        pred = zeros(n,1);

        for i = 1:n

            B = compress_evidence(I.CBPA{i},model);

            pred(i) = fuse_and_predict(B,K,PPT);

        end

        fold_acc(l) = mean(pred == I.y);

    end

    score = mean(fold_acc);

end


function [best_c,best_acc] = ...
    select_candidate(candidates,scores)

    best_acc = max(scores);

    idx = abs(scores-best_acc) <= 1e-12;

    best_c = min(candidates(idx));

    best_acc = scores( ...
        find(candidates == best_c,1));

end


%% ================================================================
% 11. Exact Hierarchical Tree Cutting
%% ================================================================

function id = cut_tree_exact(Z,d,c)

    assert(c >= 1 && c <= d, ...
        'Invalid number of clusters.');

    if c == 1

        id = ones(d,1);
        return;

    elseif c == d

        id = (1:d).';
        return;

    end

    parent = 1:d;

    representatives = zeros(2*d-1,1);

    representatives(1:d) = (1:d).';

    for t = 1:d-c

        a = Z(t,1);

        b = Z(t,2);

        ra = representatives(a);

        rb = representatives(b);

        while parent(ra) ~= ra

            ra = parent(ra);

        end

        while parent(rb) ~= rb

            rb = parent(rb);

        end

        parent(rb) = ra;

        representatives(d+t) = ra;

    end

    roots = zeros(d,1);

    for i = 1:d

        r = i;

        while parent(r) ~= r

            r = parent(r);

        end

        roots(i) = r;

    end

    [~,~,id] = unique(roots,'stable');

    id = id(:);

    assert(numel(unique(id)) == c, ...
        'Incorrect exact tree cut.');

end


%% ================================================================
% 12. Cluster Compression Model
%% ================================================================

function model = build_cluster_model(id,base_w,K)

    id = id(:);

    base_w = base_w(:);

    c = numel(unique(id));

    members = cell(c,1);

    cluster_w = cell(c,1);

    for q = 1:c

        idx = find(id == q);

        assert(~isempty(idx), ...
            'Empty cluster detected.');

        w = base_w(idx);

        s = sum(w);

        if ~isfinite(s) || s <= 1e-12

            w = ones(numel(idx),1)/numel(idx);

        else

            w = w/s;

        end

        members{q} = idx;

        cluster_w{q} = w;

    end

    model = struct();

    model.c = c;

    model.K = K;

    model.cluster_id = id;

    model.members = members;

    model.cluster_w = cluster_w;

    model.base_w = base_w;

end


function model = identity_model(d,K)

    model = build_cluster_model( ...
        (1:d).',ones(d,1),K);

end


function B = compress_evidence(CBPA,model)

    assert(size(CBPA,1) == ...
        numel(model.cluster_id), ...
        'Evidence dimension mismatch.');

    B = zeros(model.c,size(CBPA,2));

    for q = 1:model.c

        idx = model.members{q};

        w = model.cluster_w{q};

        B(q,:) = normalize_bba( ...
            w(:).'*CBPA(idx,:));

    end

end


%% ================================================================
% 13. Dempster Combination and Pignistic Transformation
%% ================================================================

function [pred,betP] = fuse_and_predict(B,K,PPT)

    m = B(1,:);

    for q = 2:size(B,1)

        m = DS_matrix_combination(K,m,B(q,:));

    end

    m = normalize_bba(m);

    betP = m*PPT;

    [~,pred] = max(betP);

end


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
% 14. Ground-Truth Pairwise Clustering Metrics
%
% Redundant recall:
%   Fraction of known redundant pairs assigned together.
%
% Redundant precision:
%   Fraction of merged pairs that are known redundant pairs.
%
% False merge rate:
%   Fraction of designated nonredundant/protected pairs
%   assigned to the same cluster.
%% ================================================================

function [recall,precision,F1,false_merge] = ...
    pairwise_clustering_metrics(id,truth)

    id = id(:);

    d = numel(id);

    upper = triu(true(d),1);

    merged = id == id.';

    positive = truth.redundant_pairs & upper;

    negative = truth.protected_pairs & upper;

    merged = merged & upper;

    TP = sum(merged(:) & positive(:));

    num_positive = sum(positive(:));

    num_merged = sum(merged(:));

    if num_positive > 0

        recall = TP/num_positive;

    else

        recall = NaN;

    end

    if num_merged > 0

        precision = TP/num_merged;

    else

        precision = NaN;

    end

    if num_positive > 0

        FP = sum(merged(:) & ~positive(:));

        FN = num_positive-TP;

        F1 = 2*TP/max(2*TP+FP+FN,1);

    else

        F1 = NaN;

    end

    num_negative = sum(negative(:));

    if num_negative > 0

        false_merge = ...
            sum(merged(:) & negative(:))/num_negative;

    else

        false_merge = NaN;

    end

end


%% ================================================================
% 15. Conditional BetP Association
%
% For each class:
%   calculate Spearman association between source-level
%   BetP components over held-out test samples.
%
% For each pair of sources:
%   average absolute associations over class components
%   and then over true classes.
%
% Constant components have undefined correlation and are
% omitted rather than interpreted as independence.
%% ================================================================

function R = conditional_betp_association(P,y,K)

    [~,d,~] = size(P);

    R = nan(d,d);

    y = y(:);

    for i = 1:d-1

        for j = i+1:d

            total = 0;
            total_weight = 0;

            for k = 1:K

                idx = y == k;

                nk = sum(idx);

                if nk < 4
                    continue;
                end

                component_values = nan(K,1);

                for h = 1:K

                    a = P(idx,i,h);

                    b = P(idx,j,h);

                    a = a(:);
                    b = b(:);

                    if std(a) <= 1e-12 || ...
                            std(b) <= 1e-12

                        continue;

                    end

                    r = corr(a,b, ...
                        'Type','Spearman', ...
                        'Rows','complete');

                    if isfinite(r)

                        component_values(h) = abs(r);

                    end

                end

                valid = isfinite(component_values);

                if any(valid)

                    total = total+ ...
                        nk*mean(component_values(valid));

                    total_weight = total_weight+nk;

                end

            end

            if total_weight > 0

                R(i,j) = total/total_weight;

                R(j,i) = R(i,j);

            end

        end

    end

end


function val = mean_off_diagonal(R)

    d = size(R,1);

    if d < 2

        val = NaN;
        return;

    end

    idx = triu(true(d),1);

    v = R(idx);

    val = mean(v,'omitnan');

end


%% 15.1 Matched Intercluster Association
%
% Compare the same set of cluster pairs before and after
% compression, instead of comparing all feature pairs
% against a different number of compressed pairs.

function [pre,post] = matched_intercluster_association( ...
    R_feature,R_cluster,members)

    c = numel(members);

    if c < 2

        pre = NaN;
        post = NaN;
        return;

    end

    pre_values = [];

    post_values = [];

    for a = 1:c-1

        for b = a+1:c

            block = R_feature( ...
                members{a},members{b});

            pre_pair = mean(block(:),'omitnan');

            post_pair = R_cluster(a,b);

            if isfinite(pre_pair) && isfinite(post_pair)

                pre_values(end+1,1) = pre_pair;

                post_values(end+1,1) = post_pair;

            end

        end

    end

    pre = mean(pre_values,'omitnan');

    post = mean(post_values,'omitnan');

end


%% ================================================================
% 16. Classification and Calibration Metrics
%% ================================================================

function [BA,F1] = classification_metrics(C)

    TP = diag(C);

    precision = TP./max(sum(C,1).',1);

    recall = TP./max(sum(C,2),1);

    f1 = 2*precision.*recall./ ...
        max(precision+recall,eps);

    BA = mean(recall);

    F1 = mean(f1);

end


function ece = expected_calibration_error(P,y,M)

    [confidence,pred] = max(P,[],2);

    correct = double(pred == y(:));

    edges = linspace(0,1,M+1);

    N = numel(y);

    ece = 0;

    for b = 1:M

        if b < M

            idx = confidence >= edges(b) & ...
                  confidence < edges(b+1);

        else

            idx = confidence >= edges(b) & ...
                  confidence <= edges(b+1);

        end

        if any(idx)

            acc_bin = mean(correct(idx));

            conf_bin = mean(confidence(idx));

            ece = ece+ ...
                sum(idx)/N*abs(acc_bin-conf_bin);

        end

    end

end


%% ================================================================
% 17. Stratified Evaluation Subsampling
%% ================================================================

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

    if max_samples >= K

        allocation = max(allocation,1);

    end

    allocation = min(allocation,counts);

    while sum(allocation) < max_samples

        deficit = target-allocation;

        deficit(allocation >= counts) = -inf;

        [~,k] = max(deficit);

        allocation(k) = allocation(k)+1;

    end

    minimum = zeros(K,1);

    if max_samples >= K

        minimum(:) = 1;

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

end


%% ================================================================
% 18. Nested Validation Index Audit
%% ================================================================

function audit_nested_model(model,y,opts)

    v = model.validation;

    N = numel(y);

    L = opts.inner_folds;

    frequency = zeros(N,1);

    assert(numel(v.train_indices) == L);

    assert(numel(v.val_indices) == L);

    assert(numel(v.eval_indices) == L);

    for l = 1:L

        tr = v.train_indices{l}(:);

        va = v.val_indices{l}(:);

        ev = v.eval_indices{l}(:);

        validate_indices(tr,N);
        validate_indices(va,N);
        validate_indices(ev,N);

        assert(isempty(intersect(tr,va)), ...
            'Inner train/validation overlap.');

        assert(numel(union(tr,va)) == N, ...
            'Incomplete inner partition.');

        assert(all(ismember(ev,va)), ...
            'Evaluation samples outside validation.');

        assert(numel(ev) <= opts.max_eval_samples, ...
            'Evaluation sample budget exceeded.');

        frequency(va) = frequency(va)+1;

        audit_oof_assignment( ...
            v.inner_oof_assignment{l}, ...
            y(tr),opts.reliability_folds);

    end

    assert(all(frequency == 1), ...
        'Inner validation folds are not exhaustive.');

    audit_oof_assignment( ...
        model.final_oof_assignment, ...
        y,opts.reliability_folds);

end


function audit_oof_assignment(assignment,y,requested_L)

    assignment = assignment(:);
    y = y(:);

    counts = accumarray(y,1);

    L = min(requested_L,min(counts));

    assert(numel(assignment) == numel(y), ...
        'Incorrect reliability assignment size.');

    assert(all(ismember(assignment,1:L)), ...
        'Invalid reliability folds.');

    for l = 1:L

        tr = assignment ~= l;

        va = assignment == l;

        assert(any(tr) && any(va), ...
            'Empty reliability fold.');

        assert(numel(unique(y(tr))) == ...
               numel(unique(y)), ...
            'Class missing from reliability fitting data.');

    end

end


function validate_indices(idx,N)

    assert(~isempty(idx));

    assert(all(idx == floor(idx)));

    assert(all(idx >= 1 & idx <= N));

    assert(numel(unique(idx)) == numel(idx));

end


%% ================================================================
% 19. Aggregate Statistics
%% ================================================================

function A = aggregate_folds(X)

    S = size(X,1);

    M = size(X,2);

    A = nan(S,M);

    for s = 1:S

        for m = 1:M

            x = reshape(X(s,m,:,:),[],1);

            A(s,m) = mean(x,'omitnan');

        end

    end

end


function A = aggregate_fold_std(X)

    S = size(X,1);

    M = size(X,2);

    A = nan(S,M);

    for s = 1:S

        for m = 1:M

            x = reshape(X(s,m,:,:),[],1);

            A(s,m) = std(x,0,'omitnan');

        end

    end

end


%% ================================================================
% 20. Paired Wilcoxon Tests and Holm Correction
%% ================================================================

function T = paired_tests(A,pairs,names,higher_better)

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

        Reference(i) = names{a};

        Alternative(i) = names{b};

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
                diff,0,'method','exact');

        end

    end

    HolmP = holm_adjust(RawP);

    Significant = HolmP < 0.05;

    T = table( ...
        Reference,Alternative,Improvement, ...
        Wins,Ties,Losses,RawP,HolmP,Significant);

end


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
% 21. Publication Figure Utilities
%% ================================================================

function draw_curves(ax,x,Y,colors,markers,xlab,ylab)

    hold(ax,'on');

    for m = 1:size(Y,2)

        plot(ax,x,Y(:,m), ...
            ['-' markers{m}], ...
            'Color',colors(m,:), ...
            'MarkerSize',6, ...
            'LineWidth',1.6, ...
            'MarkerFaceColor',colors(m,:));

    end

    xlabel(ax,xlab);

    ylabel(ax,ylab);

    format_axes(ax);

end


function draw_grouped_bars(ax,Y,labels,colors,ylab)

    b = bar(ax,Y,'grouped');

    for m = 1:numel(b)

        b(m).FaceColor = colors(m,:);

    end

    set(ax, ...
        'XTick',1:numel(labels), ...
        'XTickLabel',labels);

    ylabel(ax,ylab);

    xlabel(ax,'Scenario');

    format_axes(ax);

end


function format_axes(ax)

    set(ax, ...
        'FontName','Times New Roman', ...
        'FontSize',12, ...
        'LineWidth',0.8, ...
        'Box','on');

    grid(ax,'on');

    ax.GridAlpha = 0.15;

end