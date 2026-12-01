function varargout = WeightedNoCluster(action, varargin)
% WeightedNoCluster.m
%
% Updated ablation version of AH-CWEC.
%
% Reliability      : OOF Balanced Accuracy
% Discriminability : Mutual Information
% Compression      : Global weighted averaging
% Clustering       : None
%
% Usage:
%   model = WeightedNoCluster('train', ...
%       X_train, y_train, means, stds, K, mode, opts);
%
%   B_weighted = WeightedNoCluster('compress', CBPA, model);
%
% Optional:
%   opts.reliability_folds = 3;
%   opts.reliability_seed  = 2026;
%
% The original interface without opts remains supported.
% No adaptive search or hierarchical clustering is performed.
% MATLAB execution has not yet been verified.

    switch lower(action)
        case 'train'
            varargout{1} = train_model(varargin{:});

        case 'compress'
            varargout{1} = compress_by_model(varargin{:});

        otherwise
            error('Unknown action. Use ''train'' or ''compress''.');
    end
end


%% ==================== 1. Training ====================

function model = train_model( ...
    X_train, y_train, means, stds, K, mode, opts)

    if nargin < 6 || isempty(mode)
        mode = 'default';
    end

    if nargin < 7 || isempty(opts)
        opts = struct();
    end

    if ~isfield(opts,'reliability_folds') || ...
            isempty(opts.reliability_folds)
        opts.reliability_folds = 3;
    end

    if ~isfield(opts,'reliability_seed') || ...
            isempty(opts.reliability_seed)
        opts.reliability_seed = 2026;
    end

    X_train = double(X_train);
    y_train = double(y_train(:));

    [N,d] = size(X_train);

    assert(N == numel(y_train) && d >= 1, ...
        'Invalid training dimensions.');

    assert(all(isfinite(X_train(:))), ...
        'Training data contains NaN or Inf.');

    assert(all(ismember(y_train,1:K)), ...
        'Invalid class labels.');

    %% OOF Balanced Accuracy

    [alpha_f,alpha_acc,assignment,L] = ...
        compute_oof_reliability( ...
        X_train,y_train,K, ...
        opts.reliability_folds, ...
        opts.reliability_seed);

    %% Mutual Information

    Q_raw = zeros(d,1);

    for f = 1:d
        Q_raw(f) = calc_mutual_information( ...
            X_train(:,f),y_train);
    end

    %% Min-Max normalization

    qmin = min(Q_raw);
    qmax = max(Q_raw);

    if qmax > qmin
        Q_f = (Q_raw-qmin)/(qmax-qmin);
    else
        Q_f = ones(d,1);
    end

    %% Joint feature weights (consistent with W4)

    base_w = (alpha_f+1e-6).*(Q_f+1e-6);

    %% Global weight normalization

    s = sum(base_w);

    if ~isfinite(s) || s <= 1e-12
        w = ones(d,1)/d;
    else
        w = base_w/s;
    end

    %% Store model

    model = struct();

    model.w = w;
    model.base_w = base_w;

    model.alpha_f = alpha_f;
    model.Q_f = Q_f;
    model.Q_raw = Q_raw;

    model.K = K;
    model.mode = mode;
    model.c = 1;

    model.weight_mode = 'W4';
    model.reliability_type = 'OOF Balanced Accuracy';
    model.discriminability_type = 'Mutual Information';

    model.oof_accuracy = alpha_acc;
    model.oof_balanced_accuracy = alpha_f;
    model.oof_assignment = assignment;

    model.reliability_folds = L;
    model.reliability_seed = opts.reliability_seed;

    model.options = opts;

    % means and stds are retained in the interface for compatibility.
    % Reliability estimation independently refits Gaussian parameters
    % within each OOF training subset.

end


%% ==================== 2. Compression ====================

function B_weighted = compress_by_model(CBPA,model)

    assert(size(CBPA,1) == numel(model.w), ...
        'Feature dimension mismatch.');

    assert(size(CBPA,2) == 2^model.K-1, ...
        'BPA dimension mismatch.');

    B_weighted = model.w.'*CBPA;

    B_weighted = normalize_bba(B_weighted);

end


%% ==================== 3. OOF Reliability ====================

function [alpha_ba,alpha_acc,assignment,L] = ...
    compute_oof_reliability(X,y,K,requested_folds,seed)

    [N,d] = size(X);

    counts = accumarray(y,1,[K,1]);

    L = min(requested_folds,min(counts));

    assert(L >= 2 && L == floor(L), ...
        'Insufficient samples or invalid OOF fold count.');

    %% Preserve external random state

    old_rng = rng;
    cleanup = onCleanup(@() rng(old_rng));

    rng(seed,'twister');

    cv = cvpartition(y,'KFold',L);

    preds = zeros(N,d);
    assignment = zeros(N,1);

    %% Independent OOF prediction

    for l = 1:L

        tr = training(cv,l);
        va = test(cv,l);

        assert(~any(tr & va), ...
            'OOF training/validation overlap.');

        assert(all(assignment(va) == 0), ...
            'Repeated OOF evaluation samples.');

        [mu,sigma] = estimate_gaussian( ...
            X(tr,:),y(tr),K);

        preds(va,:) = predict_features( ...
            X(va,:),mu,sigma,K);

        assignment(va) = l;

    end

    assert(all(assignment > 0), ...
        'Incomplete OOF predictions.');

    %% Ordinary OOF Accuracy

    correct = preds == y;

    alpha_acc = mean(correct,1).';

    %% OOF Balanced Accuracy

    class_recall = zeros(K,d);

    for k = 1:K
        class_recall(k,:) = ...
            mean(correct(y == k,:),1);
    end

    alpha_ba = mean(class_recall,1).';

end


%% ==================== 4. Gaussian Estimation ====================

function [means,stds] = estimate_gaussian(X,y,K)

    d = size(X,2);

    means = zeros(K,d);
    stds = zeros(K,d);

    for k = 1:K

        Xk = X(y == k,:);

        assert(~isempty(Xk), ...
            'Missing class in OOF training data.');

        means(k,:) = mean(Xk,1);
        stds(k,:) = std(Xk,0,1);

    end

    stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

end


%% ==================== 5. Feature Prediction ====================

function preds = predict_features(X,means,stds,K)

    [N,d] = size(X);

    best_logp = -inf(N,d);
    preds = ones(N,d);

    for k = 1:K

        sigma = stds(k,:);

        logp = -log(sigma) ...
               -0.5*log(2*pi) ...
               -0.5*((X-means(k,:))./sigma).^2;

        mask = logp > best_logp;

        best_logp(mask) = logp(mask);
        preds(mask) = k;

    end

end


%% ==================== 6. Mutual Information ====================

function mi = calc_mutual_information(x,y)

    x = x(:);
    y = y(:);

    num_bins = 10;
    n = numel(x);

    if max(x) == min(x)
        mi = 0;
        return;
    end

    %% Equal-width discretization

    edges = linspace( ...
        min(x)-eps,max(x)+eps,num_bins+1);

    [~,x_bin] = histc(x,edges);

    x_bin(x_bin == num_bins+1) = num_bins;

    assert(all(x_bin >= 1 & x_bin <= num_bins), ...
        'Invalid MI bin assignment.');

    %% Empirical mutual information

    classes = unique(y);

    mi = 0;

    for i = 1:num_bins

        p_x = sum(x_bin == i)/n;

        if p_x == 0
            continue;
        end

        for j = 1:numel(classes)

            p_y = sum(y == classes(j))/n;

            p_xy = sum( ...
                x_bin == i & y == classes(j))/n;

            if p_xy > 0
                mi = mi+p_xy*log2(p_xy/(p_x*p_y));
            end

        end

    end

    mi = max(mi,0);

end


%% ==================== 7. BPA Normalization ====================

function m = normalize_bba(m)

    m = max(m,0);

    s = sum(m);

    if ~isfinite(s) || s < 1e-12
        m = ones(size(m))/numel(m);
    else
        m = m/s;
    end

end