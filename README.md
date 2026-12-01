# AH-CWEC

## Agglomerative Hierarchical Cluster-Weighted Evidence Compression for Evidence Fusion

This repository contains the MATLAB implementation, benchmark datasets, experimental results, and reproducibility materials for AH-CWEC.

## 1. Overview

AH-CWEC is a redundancy-aware evidence compression framework for Dempster–Shafer evidence fusion. The proposed framework integrates:

- Out-of-fold balanced accuracy for feature reliability estimation.
- Mutual information for feature discriminability evaluation.
- Rank-correlation-based hierarchical clustering.
- Adaptive cluster selection under nested cross-validation.
- Intra-cluster weighted soft evidence compression.
- Inter-cluster Dempster combination and pignistic decision-making.

The framework aims to mitigate redundancy-induced repeated reinforcement without assuming that evidence compression establishes statistical independence among the resulting evidence sources.

## 2. Repository Structure

- CODE/: MATLAB source code and experimental scripts.
- DATASET/: Benchmark datasets used in the experiments.
- RESULTS/: Experimental results, statistical analyses, and publication figures.

## 3. Requirements

- MATLAB
- Statistics and Machine Learning Toolbox

## 4. Core Implementation

The main implementation of AH-CWEC is provided in:

- ClusterCompress_Nested_Weight.m

The supporting functions include:

- Gaussian_BPA.m
- DS_matrix_combination.m
- ClusterCompress_Nested_Ablation.m

## 5. Experimental Scripts

| Script | Description |
| --- | --- |
| main_numerical.m | Numerical example and theoretical verification |
| main_Progressive_Redundancy_Removal_Analysis.m | Progressive redundancy removal analysis |
| experiment1.m | Ablation study |
| experiment2.m | Cluster-number sensitivity analysis |
| experiment2_soybean_diagnosis.m | Diagnostic analysis of the Soybean dataset |
| experiment3.m | Comparative classification experiments |
| experiment4.m | High-dimensional evaluation |
| experiment5.1.m | Redundancy injection robustness analysis |
| experiment5.2.m | Feature corruption robustness analysis |
| experiment6.m | Controlled dependence and redundancy analysis |

## 6. Experimental Configuration

The main experimental protocol employs:

- 20 repeated runs.
- Five-fold stratified outer cross-validation.
- Three-fold inner cross-validation for adaptive cluster selection.
- Three-fold out-of-fold reliability estimation.
- Average-linkage hierarchical clustering.
- Kendall rank correlation as the default association measure.
- Mutual information for feature discriminability evaluation.

Experiment-specific random seeds and parameter settings are specified in the corresponding MATLAB scripts.

## 7. Reproducing the Experiments

1. Download or clone this repository.
2. Open MATLAB and navigate to the CODE directory.
3. Add the CODE directory to the MATLAB search path.
4. Ensure that the dataset paths point to the DATASET directory.
5. Execute the corresponding experimental script.

The supplied experimental results and figures are available in the RESULTS directory. Output paths are specified in the individual scripts.

## 8. Benchmark Datasets

The DATASET directory contains 13 benchmark datasets:

- Balance Scale
- Diabetes
- Haberman
- Iris
- Liver Disorders
- Planning
- Seeds
- Sonar
- Soybean
- Wine
- Musk (Version 1)
- Colon Cancer
- Leukemia

Dataset-specific preprocessing and loading configurations should be consulted together with the corresponding experimental scripts.

## 9. Experimental Results

The RESULTS directory provides numerical results, comparative evaluations, statistical analyses, robustness experiments, and controlled simulation results.

## 10. Citation

Citation information will be updated upon publication of the associated manuscript.
