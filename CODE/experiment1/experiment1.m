%% ================================================================
% campare2.m
%
% Experiment 2:
% Sensitivity Analysis of Cluster Number
% and Comparison of Search Strategies
%
% Part A:
%   Fixed-c sensitivity analysis (c = 1,...,d)
%
% Part B:
%   Exhaustive Search vs. Coarse-to-Fine Search
%
% Final AH-CWEC:
%   Reliability      : OOF Balanced Accuracy
%   Discriminability : Mutual Information
%   Topology         : Absolute Kendall
%   Linkage          : Average
%
% Experimental protocol:
%   Outer CV       : 20 runs x 5-fold
%   Inner CV       : 3-fold
%   Reliability CV : 3-fold
%   Random seeds   : 2026,...,2045
%
% Dependencies:
%   ClusterCompressA_Kendall_MI.m
%   Gaussian_BPA.m
%   DS_matrix_combination.m
%
% Outputs:
%   Experiment2_Sensitivity_Results.xlsx
%   Experiment2_Sensitivity_RawResults.mat
%   Experiment2_Sensitivity_AllDatasets.jpg
%   Experiment2_Sensitivity_AllDatasets.pdf
%
% All outputs are saved in the parent directory.
%
% Note:
%   Descriptive peak c is not used for adaptive model selection.
%   This script has not been executed in MATLAB for verification.
%% ================================================================

clc;
clear;
close all;

%% 1. Experimental Configuration

num_runs = 20;
Kfold = 5;

base_seed = 2026;
run_seeds = base_seed+(0:num_runs-1);

inner_folds = 3;
reliability_folds = 3;

max_eval_samples = 250;

M_grid = 12;
fine_radius = 2;
threshold_tol = 1e-5;

inner_seed_offset = 10000;
reliability_seed_offset = 50000;

mode = 'default';
sim_mode = 'exact';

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

num_datasets = size(datasets,1);

%% 3. Path Configuration

code_dir = fileparts(mfilename('fullpath'));

if isempty(code_dir)
    code_dir = pwd;
end

parent_dir = fileparts(code_dir);

data_dir = code_dir;

addpath(code_dir);

output_file = fullfile(parent_dir, ...
    'Experiment2_Sensitivity_Results.xlsx');

raw_mat_file = fullfile(parent_dir, ...
    'Experiment2_Sensitivity_RawResults.mat');

combined_jpg_file = fullfile(parent_dir, ...
    'Experiment2_Sensitivity_AllDatasets.jpg');

combined_pdf_file = fullfile(parent_dir, ...
    'Experiment2_Sensitivity_AllDatasets.pdf');

%% 4. Dependency Check

required_functions = {
    'ClusterCompressA_Kendall_MI'
    'Gaussian_BPA'
    'DS_matrix_combination'
};

for i = 1:numel(required_functions)

    assert(exist(required_functions{i},'file') ~= 0, ...
        'Missing dependency: %s.m',required_functions{i});

end

%% 5. Figure Configuration

line_colors = [
    0.0000,0.4470,0.7410;
    0.8500,0.3250,0.0980;
    0.9290,0.6940,0.1250;
    0.4940,0.1840,0.5560;
    0.4660,0.6740,0.1880;
    0.3010,0.7450,0.9330;
    0.6350,0.0780,0.1840;
    0.2500,0.2500,0.2500;
    0.0000,0.6000,0.5000;
    0.8000,0.4000,0.7000
];

best_marker_color = [0.4940,0.1840,0.5560];

combined_fig = figure( ...
    'Visible','off', ...
    'Position',[50,80,2200,850], ...
    'Color','w');

ncols = min(5,num_datasets);
nrows = ceil(num_datasets/ncols);

tl = tiledlayout(combined_fig,nrows,ncols, ...
    'TileSpacing','compact', ...
    'Padding','compact');

xlabel(tl,'Number of clusters, c', ...
    'FontName','Times New Roman', ...
    'FontSize',13);

ylabel(tl,'Classification Accuracy (%)', ...
    'FontName','Times New Roman', ...
    'FontSize',13);

%% 6. Result Containers

all_sensitivity_tables = cell(num_datasets,1);
all_sensitivity_accuracy = cell(num_datasets,1);
all_sensitivity_time = cell(num_datasets,1);

all_exhaustive_search = cell(num_datasets,1);
all_coarse_search = cell(num_datasets,1);

all_fold_assignment = cell(num_datasets,1);
all_validation_records = cell(num_datasets,1);

SummaryTable = table();
SearchComparisonTable = table();

fprintf('============================================================\n');
fprintf('Experiment 2: Sensitivity and Search Comparison\n');
fprintf('============================================================\n');
fprintf('Outer CV       : %d-fold x %d runs\n',Kfold,num_runs);
fprintf('Inner CV       : %d-fold\n',inner_folds);
fprintf('Reliability CV : %d-fold\n',reliability_folds);
fprintf('Weighting      : OOF Balanced Accuracy + MI\n');
fprintf('Topology       : Kendall + Average Linkage\n');
fprintf('Coarse grid M  : %d\n',M_grid);
fprintf('Fine radius    : %d\n',fine_radius);
fprintf('============================================================\n');

%% ================================================================
% 7. Dataset Loop
%% ================================================================

for ds = 1:num_datasets

    dataset_name = datasets{ds,1};
    data_file = fullfile(data_dir,datasets{ds,2});

    K = datasets{ds,3};

    %% 7.1 Read dataset

    [X,y] = load_dataset(data_file,K);

    [N,d] = size(X);

    PPT = build_ppt(K);

    fprintf('\n############################################################\n');
    fprintf('Dataset %d/%d: %s\n',ds,num_datasets,dataset_name);
    fprintf('Samples=%d | Features=%d | Classes=%d\n',N,d,K);
    fprintf('############################################################\n');

    %% 7.2 Sensitivity containers
    % Dimensions: run x fold x c

    sensitivity_acc = zeros(num_runs,Kfold,d);

    sensitivity_train_time = zeros(num_runs,Kfold,d);
    sensitivity_test_time = zeros(num_runs,Kfold,d);
    sensitivity_total_time = zeros(num_runs,Kfold,d);

    fullDS_acc = zeros(num_runs,Kfold);

    %% Exhaustive search containers

    exhaustive_selected_c = zeros(num_runs,Kfold);
    exhaustive_candidate_count = zeros(num_runs,Kfold);
    exhaustive_search_time = zeros(num_runs,Kfold);
    exhaustive_outer_acc = zeros(num_runs,Kfold);
    exhaustive_inner_acc = zeros(num_runs,Kfold);

    %% Coarse-to-fine search containers

    coarse_selected_c = zeros(num_runs,Kfold);
    coarse_candidate_count = zeros(num_runs,Kfold);
    coarse_search_time = zeros(num_runs,Kfold);
    coarse_outer_acc = zeros(num_runs,Kfold);
    coarse_inner_acc = zeros(num_runs,Kfold);

    %% Additional raw records

    fold_assignment = zeros(N,num_runs);

    validation_records = cell(num_runs,Kfold);

    exhaustive_scores = cell(num_runs,Kfold);
    coarse_scores = cell(num_runs,Kfold);
    coarse_candidates_all = cell(num_runs,Kfold);

    %% ============================================================
    % 8. Repeated Outer Cross-Validation
    %% ============================================================

    for run = 1:num_runs

        rng(run_seeds(run),'twister');

        outer_cv = cvpartition(y,'KFold',Kfold);

        for fold = 1:Kfold

            %% 8.1 Outer training and test sets

            tr = find(training(outer_cv,fold));
            te = find(test(outer_cv,fold));

            assert(isempty(intersect(tr,te)), ...
                'Outer training/test overlap.');

            Xtr = X(tr,:);
            ytr = y(tr);

            Xte = X(te,:);
            yte = y(te);

            fold_assignment(te,run) = fold;

            %% 8.2 Random seeds

            inner_seed = base_seed+inner_seed_offset+ ...
                (run-1)*Kfold+fold;

            reliability_seed = ...
                inner_seed+reliability_seed_offset;

            opts = struct( ...
                'reliability_folds',reliability_folds, ...
                'reliability_seed',reliability_seed);

            %% 8.3 Outer Gaussian parameters

            [outer_means,outer_stds] = ...
                estimate_gaussian(Xtr,ytr,K);

            %% ====================================================
            % 9. Part B: Independent Nested Search Comparison
            %
            % Both search strategies use exactly the same
            % inner-fold models and validation samples.
            %% ====================================================

            timer_prepare = tic;

            [inner_models,validation] = prepare_inner_models( ...
                Xtr,ytr,K,mode,sim_mode, ...
                inner_folds,reliability_folds, ...
                max_eval_samples, ...
                inner_seed,reliability_seed);

            prepare_time = toc(timer_prepare);

            %% Alternate search execution order

            if mod((run-1)*Kfold+fold,2) == 1

                EX = exhaustive_search( ...
                    inner_models,d,K,PPT);

                CF = coarse_to_fine_search( ...
                    inner_models,d,K,PPT, ...
                    M_grid,fine_radius,threshold_tol);

            else

                CF = coarse_to_fine_search( ...
                    inner_models,d,K,PPT, ...
                    M_grid,fine_radius,threshold_tol);

                EX = exhaustive_search( ...
                    inner_models,d,K,PPT);

            end

            %% Verify identical candidate evaluation

            assert(all(abs( ...
                EX.scores(CF.candidates)-CF.scores) ...
                <= 1e-12), ...
                'Inconsistent candidate evaluation.');

            assert(CF.best_accuracy <= ...
                EX.best_accuracy+1e-12, ...
                'Coarse search exceeds exhaustive optimum.');

            %% Store exhaustive search results

            exhaustive_selected_c(run,fold) = EX.best_c;

            exhaustive_candidate_count(run,fold) = ...
                numel(EX.candidates);

            exhaustive_search_time(run,fold) = ...
                prepare_time+EX.search_time;

            exhaustive_inner_acc(run,fold) = ...
                EX.best_accuracy;

            exhaustive_scores{run,fold} = EX.scores;

            %% Store coarse-to-fine search results

            coarse_selected_c(run,fold) = CF.best_c;

            coarse_candidate_count(run,fold) = ...
                numel(CF.candidates);

            coarse_search_time(run,fold) = ...
                prepare_time+CF.search_time;

            coarse_inner_acc(run,fold) = ...
                CF.best_accuracy;

            coarse_scores{run,fold} = CF.scores;

            coarse_candidates_all{run,fold} = ...
                CF.candidates;

            %% Save inner-validation records

            validation.outer_train_indices = tr;
            validation.outer_test_indices = te;

            validation_records{run,fold} = validation;

            %% ====================================================
            % 10. Final Outer-Training Model
            %
            % Use the updated non-adaptive AH-CWEC function.
            %
            % The weights and hierarchical tree are fitted once
            % and reused for all fixed-c configurations.
            %% ====================================================

            timer_train = tic;

            base_model = ClusterCompressA_Kendall_MI( ...
                'train', ...
                Xtr,ytr, ...
                outer_means,outer_stds,K, ...
                mode,d,sim_mode,opts);

            base_train_time = toc(timer_train);

            assert(base_model.c == d, ...
                'Incorrect base cluster count.');

            assert(strcmp(base_model.weight_mode,'W4'), ...
                'The updated W4 implementation is required.');

            %% ====================================================
            % 11. Generate Outer-Test BPAs
            %
            % No outer-test sample is used to select c.
            %% ====================================================

            CBPA_test = generate_CBPA_set( ...
                Xte,outer_means,outer_stds,K);

            %% 11.1 Full D-S baseline

            pred_fullDS = predict_with_model( ...
                CBPA_test,[],K,PPT);

            fullDS_acc(run,fold) = ...
                mean(pred_fullDS == yte);

            %% 11.2 Final exhaustive-search model

            model_EX = recut_model( ...
                base_model,EX.best_c);

            pred_EX = predict_with_model( ...
                CBPA_test,model_EX,K,PPT);

            exhaustive_outer_acc(run,fold) = ...
                mean(pred_EX == yte);

            %% 11.3 Final coarse-to-fine model

            model_CF = recut_model( ...
                base_model,CF.best_c);

            pred_CF = predict_with_model( ...
                CBPA_test,model_CF,K,PPT);

            coarse_outer_acc(run,fold) = ...
                mean(pred_CF == yte);

            %% ====================================================
            % 12. Part A: Fixed-c Sensitivity Analysis
            %
            % Evaluate c = 1,...,d.
            %
            % These results are descriptive only and are not
            % used to select the adaptive cluster count.
            %% ====================================================

            for c_current = 1:d

                %% Fixed-c model construction

                timer_cut = tic;

                model_current = recut_model( ...
                    base_model,c_current);

                cut_time = toc(timer_cut);

                %% Test prediction

                timer_test = tic;

                pred_current = predict_with_model( ...
                    CBPA_test,model_current,K,PPT);

                test_time = toc(timer_test);

                %% Store accuracy

                sensitivity_acc(run,fold,c_current) = ...
                    mean(pred_current == yte);

                %% Standalone-equivalent training time

                sensitivity_train_time(run,fold,c_current) = ...
                    base_train_time+cut_time;

                sensitivity_test_time(run,fold,c_current) = ...
                    test_time;

                sensitivity_total_time(run,fold,c_current) = ...
                    base_train_time+cut_time+test_time;

            end

            %% Check c=d against Full D-S

            assert(abs( ...
                sensitivity_acc(run,fold,d)- ...
                fullDS_acc(run,fold)) <= 1e-12, ...
                'Fixed c=d differs from Full D-S.');

            %% Check independently selected configurations

            assert(abs( ...
                sensitivity_acc(run,fold,EX.best_c)- ...
                exhaustive_outer_acc(run,fold)) <= 1e-12);

            assert(abs( ...
                sensitivity_acc(run,fold,CF.best_c)- ...
                coarse_outer_acc(run,fold)) <= 1e-12);

        end

        fprintf(['[%s] Run %02d/%02d | ' ...
                 'Full DS=%.2f%% | EX=%.2f%% | CF=%.2f%%\n'], ...
            dataset_name,run,num_runs, ...
            100*mean(fullDS_acc(run,:)), ...
            100*mean(exhaustive_outer_acc(run,:)), ...
            100*mean(coarse_outer_acc(run,:)));

    end

    %% ============================================================
    % 13. Sensitivity Statistics
    %% ============================================================

    run_sensitivity_acc = reshape( ...
        mean(sensitivity_acc,2),num_runs,d);

    run_sensitivity_train = reshape( ...
        mean(sensitivity_train_time,2),num_runs,d);

    run_sensitivity_test = reshape( ...
        mean(sensitivity_test_time,2),num_runs,d);

    run_sensitivity_total = reshape( ...
        mean(sensitivity_total_time,2),num_runs,d);

    %% Mean and standard deviation across 20 runs

    mean_acc_c = 100*mean(run_sensitivity_acc,1).';
    std_acc_c = 100*std(run_sensitivity_acc,0,1).';

    mean_train_c = mean(run_sensitivity_train,1).';
    std_train_c = std(run_sensitivity_train,0,1).';

    mean_test_c = mean(run_sensitivity_test,1).';
    std_test_c = std(run_sensitivity_test,0,1).';

    mean_total_c = mean(run_sensitivity_total,1).';
    std_total_c = std(run_sensitivity_total,0,1).';

    accumulated_time_c = reshape( ...
        sum(sum(sensitivity_total_time,1),2),d,1);

    %% Full D-S statistics

    run_fullDS = mean(fullDS_acc,2);

    mean_fullDS = 100*mean(run_fullDS);
    std_fullDS = 100*std(run_fullDS);

    %% Sensitivity ranking
    %
    % c=d already represents Full D-S.
    % Therefore, Full D-S is not ranked twice.

    ranking_matrix = zeros(num_runs,d);

    for run = 1:num_runs

        ranking_matrix(run,:) = ...
            tiedrank(-run_sensitivity_acc(run,:));

    end

    mean_rank_c = mean(ranking_matrix,1).';

    %% Descriptive peak

    [peak_acc,peak_c] = max(mean_acc_c);

    peak_std = std_acc_c(peak_c);

    %% ============================================================
    % 14. Search Comparison Statistics
    %% ============================================================

    run_ex_acc = mean(exhaustive_outer_acc,2);
    run_cf_acc = mean(coarse_outer_acc,2);

    run_ex_time = mean(exhaustive_search_time,2);
    run_cf_time = mean(coarse_search_time,2);

    mean_ex_acc = 100*mean(run_ex_acc);
    std_ex_acc = 100*std(run_ex_acc);

    mean_cf_acc = 100*mean(run_cf_acc);
    std_cf_acc = 100*std(run_cf_acc);

    mean_ex_count = mean(exhaustive_candidate_count(:));
    mean_cf_count = mean(coarse_candidate_count(:));

    candidate_reduction = ...
        100*(1-mean_cf_count/mean_ex_count);

    mean_ex_c = mean(exhaustive_selected_c(:));
    std_ex_c = std(exhaustive_selected_c(:));

    mean_cf_c = mean(coarse_selected_c(:));
    std_cf_c = std(coarse_selected_c(:));

    mean_ex_time = mean(run_ex_time);
    std_ex_time = std(run_ex_time);

    mean_cf_time = mean(run_cf_time);
    std_cf_time = std(run_cf_time);

    search_speedup = ...
        mean_ex_time/max(mean_cf_time,eps);

    final_acc_diff = mean_cf_acc-mean_ex_acc;

    %% Search consistency

    exact_match = 100*mean( ...
        exhaustive_selected_c(:) == ...
        coarse_selected_c(:));

    optimal_hit = 100*mean(abs( ...
        exhaustive_inner_acc(:)- ...
        coarse_inner_acc(:)) <= 1e-12);

    validation_gap = 100*mean(max(0, ...
        exhaustive_inner_acc(:)- ...
        coarse_inner_acc(:)));

    %% ============================================================
    % 15. Dataset Sensitivity Table
    %% ============================================================

    c_values = (1:d).';

    Configuration = "c = "+string(c_values);

    accuracy_string = strings(d,1);

    for c = 1:d

        accuracy_string(c) = sprintf( ...
            '%.2f%% +/- %.2f%%', ...
            mean_acc_c(c),std_acc_c(c));

    end

    SensitivityTable = table( ...
        Configuration, ...
        c_values, ...
        mean_acc_c, ...
        std_acc_c, ...
        accuracy_string, ...
        mean_rank_c, ...
        mean_train_c, ...
        std_train_c, ...
        mean_test_c, ...
        std_test_c, ...
        mean_total_c, ...
        std_total_c, ...
        accumulated_time_c, ...
        'VariableNames',{
        'Configuration'
        'c'
        'Mean_Accuracy_Percent'
        'Std_Accuracy_Percent'
        'Mean_PlusMinus_Std'
        'Average_Rank'
        'Mean_Train_Time_PerFold_s'
        'Std_Train_Time_PerFold_s'
        'Mean_Test_Time_PerFold_s'
        'Std_Test_Time_PerFold_s'
        'Mean_Total_Time_PerFold_s'
        'Std_Total_Time_PerFold_s'
        'Accumulated_Time_AllRuns_s'
        });

    %% Full D-S reference row

    fullDS_row = table( ...
        "Full D-S", ...
        NaN, ...
        mean_fullDS, ...
        std_fullDS, ...
        string(sprintf('%.2f%% +/- %.2f%%', ...
            mean_fullDS,std_fullDS)), ...
        mean_rank_c(end), ...
        NaN,NaN,NaN,NaN,NaN,NaN,NaN, ...
        'VariableNames', ...
        SensitivityTable.Properties.VariableNames);

    SensitivityTable = [
        SensitivityTable
        fullDS_row
    ];

    all_sensitivity_tables{ds} = SensitivityTable;

    %% ============================================================
    % 16. Summary Table
    %% ============================================================

    T_summary = table( ...
        string(dataset_name), ...
        N,d,K, ...
        peak_c, ...
        string(sprintf('%.2f%% +/- %.2f%%', ...
            peak_acc,peak_std)), ...
        string(sprintf('%.2f%% +/- %.2f%%', ...
            mean_fullDS,std_fullDS)), ...
        'VariableNames',{
        'Dataset'
        'Samples'
        'Features'
        'Classes_K'
        'Descriptive_Peak_c'
        'Descriptive_Peak_Accuracy'
        'Full_DS'
        });

    SummaryTable = [
        SummaryTable
        T_summary
    ];

    %% ============================================================
    % 17. Search Comparison Table
    %% ============================================================

    T_search = table( ...
        string(dataset_name), ...
        d, ...
        mean_ex_count, ...
        mean_cf_count, ...
        candidate_reduction, ...
        mean_ex_c, ...
        std_ex_c, ...
        mean_cf_c, ...
        std_cf_c, ...
        mean_ex_time, ...
        std_ex_time, ...
        mean_cf_time, ...
        std_cf_time, ...
        search_speedup, ...
        string(sprintf('%.2f%% +/- %.2f%%', ...
            mean_ex_acc,std_ex_acc)), ...
        string(sprintf('%.2f%% +/- %.2f%%', ...
            mean_cf_acc,std_cf_acc)), ...
        final_acc_diff, ...
        exact_match, ...
        optimal_hit, ...
        validation_gap, ...
        'VariableNames',{
        'Dataset'
        'Feature_Dimension_d'
        'Exhaustive_Mean_Candidate_Count'
        'CoarseToFine_Mean_Candidate_Count'
        'Candidate_Reduction_Percent'
        'Exhaustive_Mean_Selected_c'
        'Exhaustive_Std_Selected_c'
        'CoarseToFine_Mean_Selected_c'
        'CoarseToFine_Std_Selected_c'
        'Exhaustive_Search_Mean_Time_PerFold_s'
        'Exhaustive_Search_Std_Time_PerFold_s'
        'CoarseToFine_Search_Mean_Time_PerFold_s'
        'CoarseToFine_Search_Std_Time_PerFold_s'
        'Search_Speedup_EX_over_CF'
        'Exhaustive_Final_Accuracy'
        'CoarseToFine_Final_Accuracy'
        'Accuracy_Difference_CF_minus_EX_Percent'
        'Exact_c_Match_Percent'
        'Optimal_Hit_Percent'
        'Validation_Gap_pp'
        });

    SearchComparisonTable = [
        SearchComparisonTable
        T_search
    ];

    %% ============================================================
    % 18. Save Raw Results
    %% ============================================================

    all_fold_assignment{ds} = fold_assignment;

    all_validation_records{ds} = validation_records;

    all_sensitivity_accuracy{ds} = sensitivity_acc;

    all_sensitivity_time{ds} = struct( ...
        'train',sensitivity_train_time, ...
        'test',sensitivity_test_time, ...
        'total',sensitivity_total_time);

    all_exhaustive_search{ds} = struct( ...
        'selected_c',exhaustive_selected_c, ...
        'candidate_count',exhaustive_candidate_count, ...
        'search_time',exhaustive_search_time, ...
        'inner_accuracy',exhaustive_inner_acc, ...
        'outer_accuracy',exhaustive_outer_acc, ...
        'scores',{exhaustive_scores});

    all_coarse_search{ds} = struct( ...
        'selected_c',coarse_selected_c, ...
        'candidate_count',coarse_candidate_count, ...
        'search_time',coarse_search_time, ...
        'inner_accuracy',coarse_inner_acc, ...
        'outer_accuracy',coarse_outer_acc, ...
        'candidates',{coarse_candidates_all}, ...
        'scores',{coarse_scores});

    %% ============================================================
    % 19. Original Sensitivity Line Plot
    %
    % Preserve the original plot structure:
    %   Fixed-c AH-CWEC curve
    %   Full D-S horizontal reference
    %   Descriptive peak marker
    %
    % Times New Roman; no internal figure titles.
    %% ============================================================

    ax = nexttile(tl,ds);

    hold(ax,'on');

    curve_color = line_colors(ds,:);

    %% Fixed-c sensitivity curve

    h_curve = plot(ax,c_values,mean_acc_c,'-o', ...
        'Color',curve_color, ...
        'LineWidth',1.5, ...
        'MarkerSize',4.5, ...
        'MarkerFaceColor','none');

    %% Full D-S baseline

    h_base = yline(ax,mean_fullDS,'--', ...
        'Color',[0,0,0], ...
        'LineWidth',1.1);

    %% Descriptive optimum

    h_best = plot(ax,peak_c,peak_acc,'p', ...
        'Color',best_marker_color, ...
        'MarkerEdgeColor',best_marker_color, ...
        'MarkerFaceColor',best_marker_color, ...
        'MarkerSize',11, ...
        'LineWidth',1.3);

    %% Dataset label

    xlabel(ax,sprintf('(%c) %s', ...
        char('a'+ds-1),dataset_name), ...
        'FontName','Times New Roman', ...
        'FontSize',11);

    %% Peak annotation

    if peak_c > 0.75*d

        alignment = 'right';

    else

        alignment = 'left';

    end

    text(ax,peak_c,peak_acc, ...
        sprintf('  c_{peak}=%d  ',peak_c), ...
        'FontName','Times New Roman', ...
        'FontSize',9, ...
        'Color',best_marker_color, ...
        'VerticalAlignment','bottom', ...
        'HorizontalAlignment',alignment);

    %% Axis settings

    if d <= 15

        xticks(ax,1:d);

    else

        tick_step = max(1,ceil(d/10));

        xticks(ax,unique([1:tick_step:d,d]));

    end

    xlim(ax,[0.75,d+0.25]);

    set(ax, ...
        'FontName','Times New Roman', ...
        'FontSize',11, ...
        'LineWidth',0.8, ...
        'Box','on');

    grid(ax,'on');

    ax.GridAlpha = 0.15;

    %% Shared legend shown in the first subplot

    if ds == 1

        legend(ax,[h_curve,h_base,h_best], ...
            {
            'AH-CWEC'
            'Full D-S'
            'Descriptive peak'
            }, ...
            'Location','best', ...
            'FontName','Times New Roman', ...
            'FontSize',9);

    end

    hold(ax,'off');

    %% Dataset-level console output

    fprintf('\n============================================================\n');
    fprintf('%s: Final Results\n',dataset_name);
    fprintf('============================================================\n');

    fprintf('Descriptive peak c      : %d\n',peak_c);

    fprintf('Peak accuracy           : %.2f +/- %.2f%%\n', ...
        peak_acc,peak_std);

    fprintf('Full D-S                : %.2f +/- %.2f%%\n', ...
        mean_fullDS,std_fullDS);

    fprintf('Exhaustive Search       : %.2f +/- %.2f%%\n', ...
        mean_ex_acc,std_ex_acc);

    fprintf('Coarse-to-Fine Search   : %.2f +/- %.2f%%\n', ...
        mean_cf_acc,std_cf_acc);

    fprintf('Candidate reduction     : %.2f%%\n', ...
        candidate_reduction);

    fprintf('Search speedup          : %.3fx\n', ...
        search_speedup);

    fprintf('Exact c match           : %.2f%%\n', ...
        exact_match);

    fprintf('Validation optimum hit  : %.2f%%\n', ...
        optimal_hit);

    fprintf('Accuracy difference     : %+.4f pp\n', ...
        final_acc_diff);

    fprintf('============================================================\n');

end

%% ================================================================
% 20. Reproducibility Table
%% ================================================================

ReproducibilityTable = table( ...
    [
    "Number of datasets"
    "Number of runs"
    "Outer CV"
    "Inner CV"
    "Reliability CV"
    "Base seed"
    "First run seed"
    "Last run seed"
    "Reliability indicator"
    "Discriminability indicator"
    "Topology indicator"
    "Linkage method"
    "Coarse grid M"
    "Fine radius"
    "Threshold tolerance"
    "Maximum inner evaluation samples"
    "Fixed-c function"
    "Search objective"
    "Tie-breaking"
    "Sensitivity peak"
    "Search timing"
    ], ...
    [
    string(num_datasets)
    string(num_runs)
    string(Kfold)+"-fold"
    string(inner_folds)+"-fold"
    string(reliability_folds)+"-fold"
    string(base_seed)
    string(run_seeds(1))
    string(run_seeds(end))
    "OOF Balanced Accuracy"
    "Mutual Information"
    "Absolute Kendall"
    "Average"
    string(M_grid)
    string(fine_radius)
    string(threshold_tol)
    string(max_eval_samples)
    "ClusterCompressA_Kendall_MI"
    "Mean inner-fold accuracy"
    "Prefer smaller c"
    "Descriptive only"
    "Inner preparation + candidate search"
    ], ...
    'VariableNames',{'Setting','Value'});

%% ================================================================
% 21. Export Excel Results
%% ================================================================

if isfile(output_file)

    delete(output_file);

end

writetable(SummaryTable,output_file, ...
    'Sheet','Summary');

writetable(SearchComparisonTable,output_file, ...
    'Sheet','Search Comparison');

writetable(ReproducibilityTable,output_file, ...
    'Sheet','Reproducibility');

for ds = 1:num_datasets

    writetable( ...
        all_sensitivity_tables{ds}, ...
        output_file, ...
        'Sheet',datasets{ds,1});

end

%% ================================================================
% 22. Export Original Sensitivity Figure
%% ================================================================

exportgraphics(combined_fig,combined_jpg_file, ...
    'Resolution',600);

exportgraphics(combined_fig,combined_pdf_file, ...
    'ContentType','vector');

close(combined_fig);

%% ================================================================
% 23. Save Raw MAT Results
%% ================================================================

save(raw_mat_file, ...
    'datasets', ...
    'num_runs','Kfold', ...
    'inner_folds','reliability_folds', ...
    'base_seed','run_seeds', ...
    'M_grid','fine_radius','threshold_tol', ...
    'max_eval_samples', ...
    'all_sensitivity_tables', ...
    'all_sensitivity_accuracy', ...
    'all_sensitivity_time', ...
    'all_exhaustive_search', ...
    'all_coarse_search', ...
    'all_fold_assignment', ...
    'all_validation_records', ...
    'SummaryTable', ...
    'SearchComparisonTable', ...
    'ReproducibilityTable', ...
    '-v7.3');

%% ================================================================
% 24. Final Console Output
%% ================================================================

fprintf('\n\n============================================================\n');
fprintf('EXPERIMENT 2: FINAL SUMMARY\n');
fprintf('============================================================\n');

disp(SummaryTable);

disp(SearchComparisonTable);

fprintf('Mean candidate reduction : %.2f%%\n', ...
    mean(SearchComparisonTable.Candidate_Reduction_Percent));

fprintf('Mean search speedup      : %.3fx\n', ...
    mean(SearchComparisonTable.Search_Speedup_EX_over_CF));

fprintf('Mean accuracy difference : %+.4f pp\n', ...
    mean(SearchComparisonTable. ...
    Accuracy_Difference_CF_minus_EX_Percent));

fprintf('\nOutput files:\n');

fprintf('%s\n',output_file);
fprintf('%s\n',raw_mat_file);
fprintf('%s\n',combined_jpg_file);
fprintf('%s\n',combined_pdf_file);

fprintf('============================================================\n');


%% ================================================================
% LOCAL FUNCTIONS
%% ================================================================


%% 1. Dataset Loading

function [X,y] = load_dataset(filename,K)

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
        'Dataset contains missing or nonnumeric features.');

    y_cat = categorical(T{:,end});

    assert(~any(isundefined(y_cat)), ...
        'Missing class labels.');

    classes = categories(y_cat);

    assert(numel(classes) == K, ...
        'Incorrect number of classes.');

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
            'Missing class in training data.');

        means(k,:) = mean(Xk,1);

        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | ...
        stds <= 1e-12) = 1e-10;

end


%% 3. Prepare Independent Inner-Fold Models

function [inner_models,V] = prepare_inner_models( ...
    X,y,K,mode,sim_mode,L,reliability_folds, ...
    max_eval_samples,inner_seed,reliability_seed)

    [N,d] = size(X);

    y = y(:);

    counts = accumarray(y,1,[K,1]);

    assert(all(counts >= L), ...
        'Insufficient samples for inner CV.');

    old_rng = rng;

    cleanup = onCleanup(@() rng(old_rng));

    rng(inner_seed,'twister');

    cv = cvpartition(y,'KFold',L);

    inner_models = cell(L,1);

    V = struct();

    V.inner_seed = inner_seed;
    V.reliability_seed = reliability_seed;

    V.train_indices = cell(L,1);
    V.val_indices = cell(L,1);
    V.eval_indices = cell(L,1);
    V.oof_assignment = cell(L,1);

    frequency = zeros(N,1);

    for l = 1:L

        tr = find(training(cv,l));

        va = find(test(cv,l));

        assert(isempty(intersect(tr,va)));

        assert(numel(union(tr,va)) == N);

        %% Select samples exclusively from inner validation data

        rng(inner_seed+1000+l,'twister');

        local_eval = stratified_subsample( ...
            y(va),max_eval_samples);

        ev = va(local_eval);

        assert(all(ismember(ev,va)));

        assert(isempty(intersect(tr,ev)));

        %% Fit Gaussian parameters independently

        [means,stds] = estimate_gaussian( ...
            X(tr,:),y(tr),K);

        %% OOF reliability estimation within inner training data

        opts = struct( ...
            'reliability_folds',reliability_folds, ...
            'reliability_seed',reliability_seed+l);

        %% Fit weights and hierarchical tree once

        base_model = ClusterCompressA_Kendall_MI( ...
            'train', ...
            X(tr,:),y(tr), ...
            means,stds,K, ...
            mode,d,sim_mode,opts);

        %% Generate independent validation BPAs

        CBPA_val = generate_CBPA_set( ...
            X(ev,:),means,stds,K);

        inner_models{l} = struct( ...
            'base_model',base_model, ...
            'CBPA',{CBPA_val}, ...
            'y',y(ev));

        %% Store partition records

        V.train_indices{l} = tr;

        V.val_indices{l} = va;

        V.eval_indices{l} = ev;

        V.oof_assignment{l} = ...
            base_model.oof_assignment;

        frequency(va) = frequency(va)+1;

    end

    assert(all(frequency == 1), ...
        'Incomplete inner CV partition.');

end


%% 4. Exhaustive Search

function R = exhaustive_search(inner_models,d,K,PPT)

    timer = tic;

    candidates = (1:d).';

    scores = zeros(d,1);

    for c = 1:d

        scores(c) = evaluate_candidate_c( ...
            c,inner_models,K,PPT);

    end

    [best_c,best_acc] = ...
        select_best_candidate(candidates,scores);

    R = struct( ...
        'candidates',candidates, ...
        'scores',scores, ...
        'best_c',best_c, ...
        'best_accuracy',best_acc, ...
        'search_time',toc(timer));

end


%% 5. Coarse-to-Fine Search

function R = coarse_to_fine_search( ...
    inner_models,d,K,PPT,M,fine_radius,threshold_tol)

    timer = tic;

    %% Generate coarse candidates from all inner trees

    candidates = [];

    for l = 1:numel(inner_models)

        Z = inner_models{l}.base_model.Z;

        if d == 1

            c_l = 1;

        else

            thresholds = linspace(0,Z(end,3),M);

            thresholds = max(thresholds,threshold_tol);

            c_l = zeros(numel(thresholds),1);

            for j = 1:numel(thresholds)

                c_l(j) = ...
                    d-sum(Z(:,3) <= thresholds(j));

            end

        end

        candidates = [candidates;c_l(:)];

    end

    coarse_candidates = unique([1;candidates;d]);

    %% Evaluate coarse candidates

    coarse_scores = zeros(size(coarse_candidates));

    for i = 1:numel(coarse_candidates)

        coarse_scores(i) = evaluate_candidate_c( ...
            coarse_candidates(i), ...
            inner_models,K,PPT);

    end

    [best_coarse_c,~] = select_best_candidate( ...
        coarse_candidates,coarse_scores);

    %% Generate fine candidates

    fine_candidates = ...
        (max(1,best_coarse_c-fine_radius): ...
         min(d,best_coarse_c+fine_radius)).';

    fine_candidates = setdiff( ...
        fine_candidates,coarse_candidates);

    %% Evaluate fine candidates

    fine_scores = zeros(size(fine_candidates));

    for i = 1:numel(fine_candidates)

        fine_scores(i) = evaluate_candidate_c( ...
            fine_candidates(i), ...
            inner_models,K,PPT);

    end

    %% Select final cluster count

    candidates = [
        coarse_candidates(:)
        fine_candidates(:)
    ];

    scores = [
        coarse_scores(:)
        fine_scores(:)
    ];

    [candidates,order] = sort(candidates);

    scores = scores(order);

    [best_c,best_acc] = ...
        select_best_candidate(candidates,scores);

    R = struct( ...
        'candidates',candidates, ...
        'scores',scores, ...
        'best_c',best_c, ...
        'best_accuracy',best_acc, ...
        'search_time',toc(timer));

end


%% 6. Shared Candidate Evaluation

function score = evaluate_candidate_c( ...
    c,inner_models,K,PPT)

    L = numel(inner_models);

    fold_acc = zeros(L,1);

    for l = 1:L

        I = inner_models{l};

        model = recut_model(I.base_model,c);

        pred = predict_with_model( ...
            I.CBPA,model,K,PPT);

        fold_acc(l) = mean(pred == I.y);

    end

    score = mean(fold_acc);

end


%% 7. Select Best Candidate

function [best_c,best_acc] = ...
    select_best_candidate(candidates,scores)

    best_acc = max(scores);

    tied = abs(scores-best_acc) <= 1e-12;

    % Prefer smaller c in case of equal performance.

    best_c = min(candidates(tied));

    best_acc = scores( ...
        find(candidates == best_c,1));

end


%% 8. Reconstruct Fixed-c Model
%
% Reuse the W4 weights and Kendall hierarchical tree
% estimated by ClusterCompressA_Kendall_MI.
%
% Only the cluster partition and cluster-wise
% normalized weights are changed.

function model = recut_model(base_model,c)

    d = numel(base_model.base_w);

    assert(c >= 1 && c <= d && c == floor(c), ...
        'Invalid fixed cluster count.');

    model = base_model;

    cluster_id = cut_tree_exact(base_model.Z,d,c);

    members = cell(c,1);

    cluster_w = cell(c,1);

    for q = 1:c

        idx = find(cluster_id == q);

        assert(~isempty(idx));

        w = base_model.base_w(idx);

        s = sum(w);

        if ~isfinite(s) || s <= 1e-12

            w = ones(numel(idx),1)/numel(idx);

        else

            w = w/s;

        end

        members{q} = idx;

        cluster_w{q} = w;

    end

    model.c = c;

    model.c_max = c;

    model.selected_c = c;

    model.param_used = c;

    model.cluster_id = cluster_id;

    model.members = members;

    model.cluster_w = cluster_w;

    model.validation.selected_c = c;

    assert(numel(unique(cluster_id)) == c);

end


%% 9. Exact Hierarchical Tree Cutting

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

    for t = 1:d-c

        ra = representative(Z(t,1));

        rb = representative(Z(t,2));

        while parent(ra) ~= ra

            ra = parent(ra);

        end

        while parent(rb) ~= rb

            rb = parent(rb);

        end

        parent(rb) = ra;

        representative(d+t) = ra;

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

    assert(numel(unique(id)) == c);

end


%% 10. BPA Generation

function CBPA_set = generate_CBPA_set( ...
    X,means,stds,K)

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

            CBPA(f,:) = normalize_bba(m);

        end

        CBPA_set{i} = CBPA;

    end

end


%% 11. Model Prediction

function predictions = predict_with_model( ...
    CBPA_set,model,K,PPT)

    N = numel(CBPA_set);

    predictions = zeros(N,1);

    for i = 1:N

        CBPA = CBPA_set{i};

        if isempty(model)

            B = CBPA;

        else

            B = ClusterCompressA_Kendall_MI( ...
                'compress',CBPA,model);

        end

        predictions(i) = ...
            fuse_and_predict(B,K,PPT);

    end

end


%% 12. Dempster Combination and Decision

function pred = fuse_and_predict(B,K,PPT)

    m = B(1,:);

    for q = 2:size(B,1)

        m = DS_matrix_combination(K,m,B(q,:));

    end

    m = normalize_bba(m);

    betP = m*PPT;

    [~,pred] = max(betP);

end


%% 13. Pignistic Probability Transformation Matrix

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


%% 15. Stratified Validation Subsampling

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