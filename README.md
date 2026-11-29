# SAM and MedSAM for stroke lesion segmentation

Taiseer Hasan · MSc Artificial Intelligence and Computer Science · University of Birmingham, 2026

I compared the generalist SAM model and its medically adapted counterpart, MedSAM, on T1-weighted stroke MRI from ATLAS R3.0. Each model received a box derived from the expert lesion mask. The question was how accurately each model could outline a lesion once its location was supplied.

## Start with the model comparison

Open [Frozen vs Finetuned (SAM and MedSAM)](notebooks/compare_frozen_and_fine_tuned.ipynb) to inspect the original analysis. In the dissertation’s matched held-out cohort of 384 subjects from 19 sites, mean patient-level Dice changed as follows:

| Model | Frozen | After decoder fine-tuning |
| --- | ---: | ---: |
| SAM ViT-B | 0.435 | 0.764 |
| MedSAM ViT-B | 0.564 | 0.770 |

MedSAM had the higher initial score. After fine-tuning, the paired difference between models was small (Wilcoxon signed-rank p = 0.173).


## Explore the code

| Directory | Contents |
| --- | --- |
| [Training](training/) | Slice caching, intensity normalisation and decoder fine-tuning for SAM and MedSAM. |
| [Evaluation](evaluation/) | Model sweeps, lesion fragmentation, and single-box and multiple-box experiments. |
| [Analysis notebooks](notebooks/) | Paired model comparisons and conformal lower-bound evaluations on imaging-site splits. |
| [Exploratory models](exploratory/) | Additional BiomedParse and MedSAM3 scripts, separate from the reported SAM and MedSAM comparison. |

## Running the experiments

The scripts use the original research workspace layout. Before running a script, check its input paths, output paths and checkpoint settings. Model inference and training require the appropriate GPU environment, authorised ATLAS data and checkpoints. The notebooks analyse per-subject result tables from the experiments. Notebook outputs are cleared for this release.

[ATLAS dataset and access information](https://fcon_1000.projects.nitrc.org/indi/retro/atlas.html)
