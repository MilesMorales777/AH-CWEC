% Find_All_Features_Accuracy.m
% 目的: 读取数据，计算所有特征的独立分类准确率，降序排列并导出至Excel
clc; clear; close all;

%% ================== 1. 配置区 ==================
data_file   = 'seeds.xlsx';  

%% ================== 2. 读取数据 ==================
T = readtable(data_file);
[n_rows, n_cols] = size(T);
num_features = n_cols - 1;

X_train = zeros(n_rows, num_features);
for f = 1:num_features
    col = T{:, f};
    if isnumeric(col)
        X_train(:, f) = col;
    else
        X_train(:, f) = str2double(string(col));
    end
end

if any(isnan(X_train), 'all')
    error('数据存在 NaN'); 
end

y_raw = T{:, n_cols};
y_cat = categorical(y_raw);
classes = categories(y_cat);
K = length(classes);

y_train = zeros(n_rows, 1);
for k = 1:K
    y_train(y_cat == classes{k}) = k;
end

fprintf('Dataset: %s | Samples: %d | Features: %d | Classes: %d\n', data_file, n_rows, num_features, K);

%% ================== 3. 预计算均值和标准差 ==================
means = zeros(K, num_features);
stds = zeros(K, num_features);

for k = 1:K
    class_data = X_train(y_train == k, :);
    means(k, :) = mean(class_data, 1);
    stds(k, :) = std(class_data, 0, 1);
end

%% ================== 4. 调用训练模型获取特征权重 ==================
c_max = min(3, num_features); 
model = ClusterCompressA_Kendall('train', X_train, y_train, means, stds, K, 'default_mode', c_max, 'fast');

%% ================== 5. 提取并排序全部特征准确率 ==================
accuracies = model.alpha_f;
feature_indices = (1:num_features)';

% 按照准确率从高到低排序 (降序)
[sorted_acc, sort_idx] = sort(accuracies, 'descend');
sorted_features = feature_indices(sort_idx);

% 创建标注列，直观标出最高和最低
notes = strings(num_features, 1);
notes(1) = "⭐ 最高准确率";
notes(end) = "🔻 最低准确率";

% 生成完整的降序表格
T_all = table(sorted_features, sorted_acc, notes, 'VariableNames', {'Feature_ID', 'Accuracy', 'Note'});

fprintf('\n=== 所有特征独立分类准确率排名 (降序) ===\n');
disp(T_all);

%% ================== 6. 导出结果到 Excel ==================
[~, name, ~] = fileparts(data_file);
excel_filename = sprintf('%s_All_Features_Accuracy.xlsx', name);

% 直接写入一个工作表，数据一目了然
writetable(T_all, excel_filename);

fprintf('✅ 全部特征准确率已按降序成功导出至: %s\n\n', excel_filename);