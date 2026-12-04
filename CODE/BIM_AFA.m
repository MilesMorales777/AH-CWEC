function varargout = BIM_AFA(action, varargin)
% BIM_AFA - MATLAB implementation of BIM-AFA.
%
% This implementation employs a Gaussian-based BPA generation method
% supporting 2^K - 1 nonempty subsets of the frame of discernment.
%
% Supported actions:
%   'train': Estimate model parameters, calculate attribute weights,
%            and identify non-dominated attribute subsets.
%   'apply': Transform input features using the trained model.
%
% Usage:
%   model = BIM_AFA('train', X_train, y_train);
%   X_new = BIM_AFA('apply', X, model);

    switch lower(action)
        case 'train'
            model = train_bim_afa(varargin{:});
            varargout{1} = model;
        case 'apply'
            X_new = apply_bim_afa(varargin{:});
            varargout{1} = X_new;
        otherwise
            error('Unknown action. Use ''train'' or ''apply''.');
    end
end


%% ========================= Model Training =========================
function model = train_bim_afa(X_train, y_train)
% Train the BIM-AFA model using the designated training data.
%
% Inputs:
%   X_train: Training feature matrix.
%   y_train: Training class labels.
%
% Output:
%   model: Structure containing the estimated model parameters,
%          attribute weights, and non-dominated attribute subsets.

    X_train = double(X_train);
    y_train = y_train(:);
    [n, m] = size(X_train);

    classes = unique(y_train, 'stable');
    K = numel(classes);

    % Number of nonempty subsets in the frame of discernment
    NN = 2^K - 1;

    % -------- Step 0: Z-score normalization --------

    % Estimate normalization parameters using training data
    mu = mean(X_train, 1);
    sigma = std(X_train, 0, 1);

    % Prevent division by zero for constant or near-constant features
    sigma(sigma < 1e-12) = 1;

    % Normalize the training feature matrix
    Xn = (X_train - mu) ./ sigma;

    % -------- Step 1: Construct class-conditional Gaussian models --------

    class_means = zeros(K, m);
    class_stds  = zeros(K, m);

    for c = 1:K

        % Extract training samples belonging to the current class
        idx = (y_train == classes(c));
        Xc = Xn(idx, :);

        % Estimate class-conditional Gaussian parameters
        class_means(c, :) = mean(Xc, 1);
        class_stds(c, :)  = std(Xc, 0, 1);
    end

    % Regularize small standard deviations for numerical stability
    class_stds(class_stds < 1e-6) = 1e-6;

    % -------- Step 2: Calculate average BPAs on the training set --------

    % Each BPA is represented by a 1-by-(2^K - 1) vector
    avg_bpa = zeros(m, NN);

    for i = 1:n

        % Generate feature-induced BPAs for the current training sample
        bpa_i = generate_sample_bpas( ...
            Xn(i, :), class_means, class_stds);

        % Accumulate the generated BPAs
        avg_bpa = avg_bpa + bpa_i;
    end

    % Calculate the average BPA of each attribute
    avg_bpa = avg_bpa / n;

    % -------- Step 3: Calculate FBIM-inspired attribute weights --------

    % Calculate the entropy of each attribute-level average BPA
    fb_entropy = zeros(m, 1);

    for j = 1:m
        fb_entropy(j) = entropy_safe(avg_bpa(j, :));
    end

    % Calculate the average Jensen-Shannon divergence between
    % each attribute-level BPA and the remaining attribute-level BPAs
    div_val = zeros(m, 1);

    for j = 1:m
        acc = 0;

        for k = 1:m
            if k ~= j
                acc = acc + js_divergence( ...
                    avg_bpa(j, :), avg_bpa(k, :));
            end
        end

        if m > 1
            div_val(j) = acc / (m - 1);
        else
            div_val(j) = 0;
        end
    end

    % Normalize entropy values to obtain the information quality factor
    % (IQF)
    sum_entropy = sum(fb_entropy);

    if sum_entropy < 1e-12
        IQF = ones(m,1) / m;
    else
        IQF = 1 - fb_entropy / sum_entropy;
    end

    % Normalize divergence values to obtain the similarity measure (Sim)
    sum_div = sum(div_val);

    if sum_div < 1e-12
        Sim = ones(m,1);
    else
        Sim = 1 - div_val / sum_div;
    end

    % Calculate a proxy measure of separability (SE) using singleton
    % mass variation, non-singleton masses, and information quality
    SE = zeros(m,1);

    for j = 1:m

        % Extract masses assigned to singleton subsets
        singleton_mass = avg_bpa(j, 1:K);

        % Aggregate masses assigned to all non-singleton subsets,
        % including the full frame of discernment
        non_singleton_mass = sum(avg_bpa(j, K+1:end));

        % Calculate a proxy based on singleton mass deviations
        % and non-singleton belief masses
        man_proxy = sum(abs(singleton_mass - ...
                            mean(singleton_mass))) ...
                    + non_singleton_mass;

        % Calculate the separability proxy
        SE(j) = 1 - 0.5 * man_proxy - (1 - IQF(j));
    end

    % Restrict separability scores to the interval [0, 1]
    SE = min(max(SE, 0), 1);

    % Calculate attribute weights using a formula inspired by Eq. (23)
    w = 0.5 * (Sim + (Sim .* exp(SE - Sim)));

    % Restrict attribute weights to the interval [0, 1]
    w = min(max(w, 0), 1);

    % -------- Step 4: Enumerate subsets and identify non-dominated subsets --------

    % Computational note:
    % The number of nonempty attribute subsets grows exponentially
    % with the number of attributes m. Exhaustive enumeration may
    % become computationally prohibitive when m exceeds 15.
    subsets = enumerate_subsets(m);
    num_subsets = numel(subsets);

    % Initialize subset-level evaluation measures
    subset_iqf = zeros(num_subsets, 1);
    subset_sim = zeros(num_subsets, 1);

    for s = 1:num_subsets

        % Retrieve the attribute indices of the current subset
        idx = subsets{s};

        % Construct the weighted average BPA of the current subset
        bpa_s = weighted_average_bpa(avg_bpa(idx, :), w(idx));

        % Calculate subset-level information quality
        subset_iqf(s) = 1 - entropy_safe(bpa_s) / ...
                        max(sum_entropy, 1e-12);

        % Calculate subset-level average similarity
        subset_sim(s) = mean(Sim(idx));
    end

    % Identify dominated subsets according to the two evaluation measures
    is_dominated = false(num_subsets, 1);

    for i1 = 1:num_subsets
        for i2 = 1:num_subsets

            % Skip comparison of a subset with itself
            if i1 == i2
                continue;
            end

            % Subset i1 is dominated by subset i2 if i2 is not worse
            % in either evaluation measure and is strictly better
            % in at least one measure
            if (subset_sim(i1) <= subset_sim(i2)) && ...
               (subset_iqf(i1) <= subset_iqf(i2)) ...
                    && ((subset_sim(i1) < subset_sim(i2)) || ...
                        (subset_iqf(i1) < subset_iqf(i2)))

                is_dominated(i1) = true;

                % Early termination once a dominating subset is found
                break;
            end
        end
    end

    % Extract the indices of all non-dominated subsets
    nd_idx = find(~is_dominated);

    % Retain the non-dominated attribute subsets
    nd_subsets = subsets(nd_idx);

    % -------- Step 5: Package the trained model --------

    model = struct();
    model.mu = mu;
    model.sigma = sigma;
    model.classes = classes;
    model.class_means = class_means;
    model.class_stds = class_stds;
    model.avg_bpa = avg_bpa;
    model.w = w;
    model.nd_subsets = nd_subsets;
end


%% ========================= Model Application =========================
function X_new = apply_bim_afa(X, model)
% Transform input features using the trained BIM-AFA model.
%
% Inputs:
%   X: Input feature matrix.
%   model: Trained BIM-AFA model.
%
% Output:
%   X_new: Transformed feature matrix obtained from weighted
%          aggregation of the non-dominated attribute subsets.

    X = double(X);

    % Normalize the input data using training-derived parameters
    Xn = (X - model.mu) ./ model.sigma;

    % Determine the number of samples and transformed features
    n = size(Xn, 1);
    num_new = numel(model.nd_subsets);

    % Initialize the transformed feature matrix
    X_new = zeros(n, num_new);

    for s = 1:num_new

        % Retrieve the attributes in the current non-dominated subset
        idx = model.nd_subsets{s};

        % Retrieve the corresponding attribute weights
        ws = model.w(idx);
        ws = ws(:)';

        % Calculate the sum of attribute weights
        denom = sum(ws);

        % Use uniform weights when the total weight is too small
        if denom < 1e-12
            ws = ones(size(ws)) / numel(ws);
            denom = 1;
        end

        % Construct the transformed feature through weighted aggregation
        X_new(:, s) = (Xn(:, idx) * ws') / denom;
    end
end


%% ========================= Gaussian-Based BPA Generation =========================
function bpas = generate_sample_bpas(x_row, class_means, class_stds)
% Generate feature-induced BPAs for an individual sample by calling
% the external Gaussian_BPA function.
%
% Inputs:
%   x_row: Feature vector of an individual sample.
%   class_means: Class-conditional Gaussian means.
%   class_stds: Class-conditional Gaussian standard deviations.
%
% Output:
%   bpas: Matrix containing one BPA for each attribute.

    [K, m] = size(class_means);
    NN = 2^K - 1;

    % Initialize the feature-induced BPA matrix
    bpas = zeros(m, NN);

    for j = 1:m

        % Initialize the Gaussian response vector
        g = zeros(1, K);

        % Retrieve the current feature observation
        x = x_row(j);

        % Calculate the Gaussian response of the current feature
        % observation with respect to each class-conditional model
        for c = 1:K
            mu = class_means(c, j);
            sd = class_stds(c, j);

            g(c) = exp(-((x - mu)^2) / (2 * sd^2));
        end

        % Convert the Gaussian responses into a BPA using
        % the external Gaussian-based BPA generation function
        bpas(j, :) = Gaussian_BPA(K, g);
    end
end


%% ========================= Helper: Weighted BPA Aggregation =========================
function bpa_s = weighted_average_bpa(bpa_mat, weights)
% Construct a representative BPA through weighted averaging.
%
% Inputs:
%   bpa_mat: Matrix containing the constituent BPAs.
%   weights: Corresponding aggregation weights.
%
% Output:
%   bpa_s: Normalized weighted average BPA.

    weights = weights(:);

    % Calculate the sum of aggregation weights
    denom = sum(weights);

    % Use uniform weights if the total weight is too small
    if denom < 1e-12
        weights = ones(size(weights));
        denom = sum(weights);
    end

    % Calculate the weighted average BPA
    bpa_s = (weights' * bpa_mat) / denom;

    % Normalize the resulting BPA for numerical stability
    bpa_s = bpa_s / max(sum(bpa_s), 1e-12);
end


%% ========================= Helper: Nonempty Subset Enumeration =========================
function subsets = enumerate_subsets(m)
% Enumerate all nonempty subsets of m attributes using binary masks.
%
% Input:
%   m: Number of attributes.
%
% Output:
%   subsets: Cell array containing the indices of all nonempty
%            attribute subsets.

    % Calculate the total number of nonempty subsets
    total = 2^m - 1;

    % Initialize the subset collection
    subsets = cell(total, 1);

    % Generate each subset using its corresponding binary mask
    for mask = 1:total
        subsets{mask} = find(bitget(mask, 1:m));
    end
end


%% ========================= Helper: Numerically Stable Entropy =========================
function h = entropy_safe(p)
% Calculate Shannon entropy using natural logarithms with
% numerical safeguards.
%
% Input:
%   p: Input probability or belief mass vector.
%
% Output:
%   h: Entropy value.

    % Convert the input into a row vector
    p = p(:)';

    % Normalize the input vector
    p = p / max(sum(p), 1e-12);

    % Prevent logarithms of zero
    p = max(p, 1e-12);

    % Calculate Shannon entropy
    h = -sum(p .* log(p));
end


%% ========================= Helper: Jensen-Shannon Divergence =========================
function d = js_divergence(p, q)
% Calculate the Jensen-Shannon divergence between two
% probability or belief mass vectors.
%
% Inputs:
%   p: First input vector.
%   q: Second input vector.
%
% Output:
%   d: Jensen-Shannon divergence.

    % Convert the inputs into row vectors and normalize them
    p = p(:)' / max(sum(p), 1e-12);
    q = q(:)' / max(sum(q), 1e-12);

    % Prevent numerical instability caused by zero-valued elements
    p = max(p, 1e-12);
    q = max(q, 1e-12);

    % Calculate the equally weighted mixture distribution
    m = 0.5 * (p + q);

    % Calculate the Jensen-Shannon divergence using natural logarithms
    d = 0.5 * sum(p .* log(p ./ m)) + ...
        0.5 * sum(q .* log(q ./ m));
end