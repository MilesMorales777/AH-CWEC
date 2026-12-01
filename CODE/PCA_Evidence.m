
function out = PCA_Evidence(action, X, Y, model)
% PCA_Evidence
% PCA-based dependent evidence fusion
% Su et al., MBE, 2024.
%
% Train:
%   model = PCA_Evidence('train', X_train, y_train);
%
% Apply:
%   CBPA = PCA_Evidence('apply', x, [], model);
%
% CBPA: d x (2^K-1), one BBA per principal component.
% The main program performs Dempster fusion and PPT.

switch lower(action)

    case 'train'

        [~, d] = size(X);
        K = numel(unique(Y));

        % Step 1: Standardization
        mu = mean(X, 1);
        sd = std(X, 0, 1);
        sd(sd < 1e-12) = 1;

        Z = (X - mu) ./ sd;

        % Step 2: PCA
        R = (Z' * Z) / (size(Z, 1) - 1);
        R = (R + R') / 2;

        [V, D] = eig(R);
        [~, idx] = sort(diag(D), 'descend');
        V = V(:, idx);

        % Retain all principal components
        F = Z * V;

        % Step 3: Gaussian parameters of principal components
        means = zeros(K, d);
        stds = zeros(K, d);

        for c = 1:K
            Fc = F(Y == c, :);

            means(c, :) = mean(Fc, 1);
            stds(c, :) = std(Fc, 0, 1);
        end

        stds(~isfinite(stds) | stds <= 1e-12) = 1e-10;

        model.mu = mu;
        model.sd = sd;
        model.V = V;
        model.means = means;
        model.stds = stds;
        model.K = K;

        out = model;

    case 'apply'

        % Step 4: Transform test sample
        z = (X - model.mu) ./ model.sd;
        f = z * model.V;

        K = model.K;
        d = numel(f);
        nF = 2^K - 1;

        CBPA = zeros(d, nF);

        % Step 5: Generate BBA for each principal component
        for j = 1:d

            scores = normpdf( ...
                f(j), ...
                model.means(:, j), ...
                model.stds(:, j))';

            s = sum(scores);

            if ~isfinite(s) || s <= 1e-12
                probs = ones(1, K) / K;
            else
                probs = scores / s;
            end

            % Use the same BPA generation as the main experiment
            if exist('Gaussian_BPA', 'file') == 2
                bpa = Gaussian_BPA(K, probs);
            else
                bpa = zeros(1, nF);
                bpa(1:K) = probs;
            end

            bpa = max(bpa(:)', 0);
            CBPA(j, :) = bpa / max(sum(bpa), eps);

        end

        out = CBPA;

    otherwise
        error('Unknown PCA_Evidence action.');

end

end
