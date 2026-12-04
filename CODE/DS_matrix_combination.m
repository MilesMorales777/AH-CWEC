function [outputArg1] = DS_matrix_combination(FOD, BPA1, BPA2)
% DS_matrix_combination - Matrix-based implementation of Dempster's
% combination rule for basic probability assignments (BPAs).
%
% Special thanks to Ph.D. student Lipeng Pan for his contribution.
%
% Inputs:
%   FOD: Cardinality of the frame of discernment.
%   BPA1: First basic probability assignment vector.
%   BPA2: Second basic probability assignment vector.
%
% Output:
%   outputArg1: Combined basic probability assignment vector.
%
% Matrix = BPA1' * BPA2 constructs the outer product matrix.
% Element-wise multiplication with the indicator matrices extracts
% the mass products associated with the corresponding focal elements.
% The extracted products are summed and subsequently normalized.
%
% Example of focal element ordering for FOD = 2:
% PS = {'1', '2', '12'};

if FOD == 2

    % Predefined indicator matrices for FOD = 2
    F1 = [1 0 1
          0 0 0
          1 0 0];

    F2 = [0 0 0
          0 1 1
          0 1 0];

    F3 = [0 0 0
          0 0 0
          0 0 1];

    % Construct the outer product matrix
    Matrix = BPA1' * BPA2;

    % Calculate the unnormalized combined masses
    unnormalized = [sum(sum(Matrix.*F1)), ...
                    sum(sum(Matrix.*F2)), ...
                    sum(sum(Matrix.*F3))];

    % Normalize the combined masses
    outputArg1 = unnormalized ./ sum(unnormalized);

elseif FOD == 3

    % Predefined indicator matrices for FOD = 3
    % Focal element ordering:
    % 1, 2, 3, 12, 13, 23, 123

    F1 = [1 0 0 1 1 0 1
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          1 0 0 0 1 0 0
          1 0 0 1 0 0 0
          0 0 0 0 0 0 0
          1 0 0 0 0 0 0];

    F2 = [0 0 0 0 0 0 0
          0 1 0 1 0 1 1
          0 0 0 0 0 0 0
          0 1 0 0 0 1 0
          0 0 0 0 0 0 0
          0 1 0 1 0 0 0
          0 1 0 0 0 0 0];

    F3 = [0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 1 0 1 1 1
          0 0 0 0 0 0 0
          0 0 1 0 0 1 0
          0 0 1 0 1 0 0
          0 0 1 0 0 0 0];

    F4 = [0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 1 0 0 1
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 1 0 0 0];

    F5 = [0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 1 0 1
          0 0 0 0 0 0 0
          0 0 0 0 1 0 0];

    F6 = [0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 1 1
          0 0 0 0 0 1 0];

    F7 = [0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 0
          0 0 0 0 0 0 1];

    % Construct the outer product matrix
    Matrix = BPA1' * BPA2;

    % Calculate the unnormalized combined masses
    unnormalized = [sum(sum(Matrix.*F1)), ...
                    sum(sum(Matrix.*F2)), ...
                    sum(sum(Matrix.*F3)), ...
                    sum(sum(Matrix.*F4)), ...
                    sum(sum(Matrix.*F5)), ...
                    sum(sum(Matrix.*F6)), ...
                    sum(sum(Matrix.*F7))];

    % Normalize the combined masses
    outputArg1 = unnormalized ./ sum(unnormalized);

elseif FOD == 4

    % Optimized implementation for FOD = 4 with 15 nonempty subsets
    %
    % Focal element ordering:
    % 1, 2, 3, 4, 12, 13, 14, 23, 24, 34,
    % 123, 124, 134, 234, 1234

    F1 = [1 0 0 0 1 1 1 0 0 0 1 1 1 0 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          1 0 0 0 0 1 1 0 0 0 1 1 1 0 0;
          1 0 0 0 1 0 1 0 0 0 1 1 1 0 0;
          1 0 0 0 1 1 0 0 0 0 1 1 1 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          1 0 0 0 0 0 0 0 0 0 0 1 1 0 0;
          1 0 0 0 0 0 0 0 0 0 1 0 1 0 0;
          1 0 0 0 0 0 0 0 0 0 1 1 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          1 0 0 0 0 0 0 0 0 0 0 0 0 0 0];

    F2 = [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 0 1 0 0 1 1 0 1 1 0 1 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 0 0 0 0 1 1 0 1 1 0 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 0 1 0 0 0 1 0 1 1 0 1 0;
          0 1 0 0 1 0 0 1 0 0 1 1 0 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 0 0 0 0 0 0 0 0 1 0 1 0;
          0 1 0 0 0 0 0 0 0 0 1 0 0 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 0 0 0 0 0 0 0 1 1 0 0 0;
          0 1 0 0 0 0 0 0 0 0 0 0 0 0 0];

    F3 = [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 1 0 0 1 0 1 0 1 1 0 1 1 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 1 0 0 0 0 1 0 1 1 0 1 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 1 0 0 1 0 0 0 1 1 0 1 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 1 0 0 1 0 1 0 0 1 0 1 1 0;
          0 0 1 0 0 0 0 0 0 0 0 0 1 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 1 0 0 0 0 0 0 0 1 0 0 1 0;
          0 0 1 0 0 0 0 0 0 0 1 0 1 0 0;
          0 0 1 0 0 0 0 0 0 0 0 0 0 0 0];

    F4 = [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 1 0 0 1 0 1 1 0 1 1 1 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 1 0 0 0 0 1 1 0 1 1 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 1 0 0 1 0 0 1 0 1 1 1 0;
          0 0 0 1 0 0 1 0 1 0 0 1 1 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 1 0 0 0 0 0 0 0 0 1 1 0;
          0 0 0 1 0 0 0 0 0 0 0 1 0 1 0;
          0 0 0 1 0 0 0 0 0 0 0 1 1 0 0;
          0 0 0 1 0 0 0 0 0 0 0 0 0 0 0];

    F5 = [0 0 0 0 1 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 1 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          1 1 0 0 0 0 0 0 0 0 1 1 0 0 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 1 0 0 0 0 0 0 1 0 0 0;
          0 0 0 0 1 0 0 0 0 0 1 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 1 0 0 0 0 0 0 0 0 0 0];

    F6 = [0 0 0 0 0 1 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 1 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 1 0 0 0 0 0 0 0 0 0;
          1 0 1 0 1 0 0 0 0 0 1 0 1 0 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 1 0 0 0 0 0 0 1 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 1 0 0 0 0 1 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 1 0 0 0 0 0 0 0 0 0];

    F7 = [0 0 0 0 0 0 1 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 1 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 1 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          1 0 0 1 1 0 0 0 0 0 1 1 0 0 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 1 0 0 0 0 1 0 0 0;
          0 0 0 0 0 0 1 0 0 0 1 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 1 0 0 0 0 0 0 0 0];

    F8 = [0 0 0 0 0 0 0 1 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 1 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 1 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 1 0 1 0 0 0 0 0 1 0 0 1 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 1 0 0 0 0 0 1 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 1 0 0 1 0 0 0 0;
          0 0 0 0 0 0 0 1 0 0 0 0 0 0 0];

    F9 = [0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 1 0 1 1 0 0 0 0 0 1 1 0 0 1;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 1 0 0 0;
          0 0 0 0 0 0 0 0 1 0 1 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 1 0 0 0 0 0 0];

    F10 = [0 0 0 0 0 0 0 0 0 1 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 1 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 1 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 1 1 0 0 0 0 0 0 1 0 1 0 1;
           0 0 0 0 0 0 0 0 0 1 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 1 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 1 0 0 0 0 0];

    F11 = [0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           1 1 1 0 1 1 1 1 1 1 0 1 1 1 1;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 1 0 0 0 0];

    F12 = [0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           1 1 0 1 1 0 1 0 1 0 1 0 1 1 1;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 1 0 0 0];

    F13 = [0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           1 0 1 1 1 1 0 0 0 1 1 1 0 1 1;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 1 0 0];

    F14 = [0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0;
           0 1 1 1 0 0 0 1 0 0 1 1 1 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 1 0];

    F15 = [0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           0 0 0 0 0 0 0 0 0 0 0 0 0 0 1;
           1 1 1 1 1 1 1 1 1 1 1 1 1 1 0];

    % Construct the outer product matrix
    Matrix = BPA1' * BPA2;

    % Calculate the unnormalized combined masses
    unnormalized = [sum(sum(Matrix.*F1)), ...
                    sum(sum(Matrix.*F2)), ...
                    sum(sum(Matrix.*F3)), ...
                    sum(sum(Matrix.*F4)), ...
                    sum(sum(Matrix.*F5)), ...
                    sum(sum(Matrix.*F6)), ...
                    sum(sum(Matrix.*F7)), ...
                    sum(sum(Matrix.*F8)), ...
                    sum(sum(Matrix.*F9)), ...
                    sum(sum(Matrix.*F10)), ...
                    sum(sum(Matrix.*F11)), ...
                    sum(sum(Matrix.*F12)), ...
                    sum(sum(Matrix.*F13)), ...
                    sum(sum(Matrix.*F14)), ...
                    sum(sum(Matrix.*F15))];

    % Normalize the combined masses
    outputArg1 = unnormalized ./ sum(unnormalized);

else

    % General implementation for FOD >= 5
    num_focal_elements = 2^FOD - 1;

    % Generate binary representations of all nonempty subsets
    focal_sets = cell(num_focal_elements, 1);

    for i = 1:num_focal_elements
        focal_sets{i} = find(dec2bin(i, FOD) == '1');
    end

    % Construct indicator matrices for focal element intersections
    F_matrices = cell(num_focal_elements, 1);

    for t = 1:num_focal_elements

        % Specify the target focal element
        target_set = focal_sets{t};

        % Initialize the corresponding indicator matrix
        F_matrix = zeros(num_focal_elements);

        for i = 1:num_focal_elements
            for j = 1:num_focal_elements

                % Retrieve the two focal elements
                set_i = focal_sets{i};
                set_j = focal_sets{j};

                % Compute the intersection of the two subsets
                intersection = intersect(set_i, set_j);

                % Check whether the intersection equals
                % the target focal element
                if isequal(intersection, target_set)
                    F_matrix(i, j) = 1;
                end
            end
        end

        % Store the indicator matrix
        F_matrices{t} = F_matrix;
    end

    % Construct the outer product matrix
    Matrix = BPA1' * BPA2;

    % Initialize the unnormalized combined mass vector
    unnormalized = zeros(1, num_focal_elements);

    % Calculate the combined mass for each focal element
    for t = 1:num_focal_elements
        unnormalized(t) = sum(sum(Matrix .* F_matrices{t}));
    end

    % Normalize the combined masses to obtain the final BPA
    outputArg1 = unnormalized ./ sum(unnormalized);

end

end