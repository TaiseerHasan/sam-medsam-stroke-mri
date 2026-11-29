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

## Follow the experiment

1. **Prepare the slices.** [Cache the images, masks and boxes](training/cache_slices.py), then [normalise a copy for SAM](training/renorm_sam_cache.py).
2. **Establish the baseline.** Evaluate frozen [SAM ViT-B](evaluation/evaluate_frozen_sam_vit_b.py) and [MedSAM ViT-B](evaluation/evaluate_frozen_medsam_vit_b.py).
3. **Adapt the decoders.** The two training scripts are [SAM](training/finetune_sam_batched.py) and [MedSAM](training/finetune_medsam_batched.py). Evaluate the resulting checkpoints using the corresponding [SAM](evaluation/eval_finetuned_sam_vitb.py) and [MedSAM](evaluation/eval_finetuned_medsam.py) scripts.
4. **Inspect the evidence.** The [paired comparison](notebooks/compare_frozen_and_fine_tuned.ipynb) analyses the change in Dice for the same subjects. The [conformal prediction notebook](notebooks/conformal_medsam_fine_tuned.ipynb) illustrates the reliability analysis for fine-tuned MedSAM.

## Inputs

These original scripts use paths from the research workspace. Training and inference require an appropriate GPU environment, authorised ATLAS data and the model checkpoints. The notebooks read experiment-specific result tables. Their saved outputs have been cleared for public sharing.

[ATLAS dataset and access information](https://fcon_1000.projects.nitrc.org/indi/retro/atlas.html)
