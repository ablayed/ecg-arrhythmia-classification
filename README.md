# ECG Arrhythmia Classification — Imbalanced Multi-Model Study

An academic applied-ML investigation comparing classical machine learning, deep learning, imbalance strategies, and unsupervised representation learning on ECG heartbeat segments.

> **Saved-output provenance:** Notebook outputs and figures are preserved from the original Kaggle run. The notebook was sanitized but not executed or retrained afterward; results were not recomputed.

## Dataset and task

The ECG Heartbeat Categorisation Dataset is derived from the MIT-BIH Arrhythmia Database. It contains 87,554 training and 21,892 held-out test segments (109,446 total), each represented by 187 points sampled at 125 Hz (about 1.5 seconds). The supplied signals have no missing values and are normalized to [0,1].

| AAMI class | Meaning |
|---|---|
| N | Normal |
| S | Supraventricular ectopic |
| V | Ventricular ectopic |
| F | Fusion |
| Q | Unknown / paced |

Training data is highly imbalanced: N is 82.77% and F is 0.73%, an approximately **113:1** N-to-F ratio. A majority-class prediction would reach 82.77% accuracy, so macro F1, per-class recall, and macro average precision matter alongside accuracy.

No dataset is included. The Kaggle distribution used is [ECG Heartbeat Categorisation Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat); its signal source is the [MIT-BIH Arrhythmia Database at PhysioNet](https://physionet.org/content/mitdb/1.0.0/). Obtain the CSV files under their applicable terms.

## Pipelines and models

The classical pipeline uses 20 engineered signal, statistical, spectral, peak, and wavelet-energy features, evaluated with class-weighted Random Forest and RBF SVM. The deep-learning pipeline consumes raw sequences shaped (187, 1) and compares a 1D-CNN, stacked BiLSTM, and CNN–BiLSTM with Squeeze-and-Excitation attention.

The 1D-CNN was systematically tuned with keras_tuner Hyperband. Separate experiments examine class weighting, SMOTE, focal loss, a convolutional autoencoder with a 32-dimensional bottleneck, K-Means, and Logistic Regression on learned representations.

## Five primary class-weighted models

Saved held-out test results from the original run:

| Model | Accuracy | Macro F1 | Weighted F1 | Macro AUROC |
|---|---:|---:|---:|---:|
| Random Forest | 0.9614 | 0.8219 | 0.9592 | 0.9820 |
| RBF SVM | 0.8905 | 0.6965 | 0.9090 | 0.9723 |
| Hyperband-tuned 1D-CNN | **0.9811** | **0.8919** | **0.9818** | **0.9933** |
| BiLSTM | 0.8501 | 0.6437 | 0.8830 | 0.9690 |
| CNN–BiLSTM–SE | 0.9487 | 0.8043 | 0.9559 | 0.9927 |

The tuned 1D-CNN was strongest by macro F1 among these five primary configurations. Macro average precision was 0.9465 for the 1D-CNN and 0.9324 for the class-weighted hybrid. Strong AUROC does not guarantee useful precision or recall for every rare class.

![Held-out macro F1 comparison across primary models](assets/model-macro-f1.png)

## Separate focal-loss ablation

A separate CNN–BiLSTM–SE experiment used focal loss **without class weights**. It achieved **0.9258 macro F1**, compared with 0.8043 for the class-weighted hybrid. This aggregate improvement came with lower rare-class recall: S fell from 0.8885 to 0.8040 and F from 0.9198 to 0.8025. The preferred configuration depends on whether overall macro F1 or sensitivity to these rare classes is prioritized; this is an experimental trade-off, not a clinical recommendation.

![Saved precision-recall curves](assets/precision-recall-curves.png)

## SMOTE comparison

SMOTE changed Random Forest macro F1 from 0.8219 to 0.7830. S recall increased by 0.1888 and F recall by 0.1420, while aggregate macro F1 declined. Resampling is not automatically beneficial and should be evaluated across classes and within leakage-safe validation folds.

![Training class distribution](assets/class-distribution.png)

## Representation learning

A convolutional autoencoder produced a 32-dimensional bottleneck. Logistic Regression on this representation scored 0.4482 macro F1 versus 0.4090 for manually engineered features. The improvement was **+0.0393**, calculated from unrounded values. K-Means achieved a 0.1447 silhouette score and 0.0225 Adjusted Rand Index, indicating poor alignment between clusters and class labels.

![Saved normalized confusion matrices](assets/normalized-confusion-matrices.png)

## Responsible use and limitations

This is an academic research prototype. It is **not a medical device or diagnostic system**, is not clinically validated, and must not be used for patient recommendations.

- The split is intra-patient: beats from the same people can occur in both training and test sets, potentially inflating generalization estimates.
- The historical cohort has narrow demographic representation; performance across populations is unknown.
- Scaling and SMOTE occurred before fold-specific GridSearchCV pipelines. Cross-validation scores may contain preprocessing or resampling leakage.
- A separately fitted test scaler in one pipeline creates train/test scaler mismatch and weakens comparability. Saved test metrics were not recomputed after sanitization and should not be interpreted as a fresh, leakage-free evaluation.
- Inter-patient and external-dataset validation, broader demographic evaluation, calibration, and clinical review are needed before broader claims.

## Installation and dataset setup

Create a Python environment and install the dependencies:

~~~bash
python -m venv .venv
pip install -r requirements.txt
~~~

Obtain the source CSV files named mitbih_train.csv and mitbih_test.csv and place them in data/. The notebook reads ECG_DATA_DIR when set; otherwise it defaults to data/.

~~~bash
# macOS/Linux
export ECG_DATA_DIR=/path/to/ecg/csv-files

# PowerShell
$env:ECG_DATA_DIR = "C:\path\to\ecg\csv-files"
~~~

Dataset files are not redistributed here.

## Open and run

Open ecg_arrhythmia_classification.ipynb in JupyterLab, classic Jupyter, or a notebook-enabled editor. Configure the CSV directory first. Hyperband search and model training can take substantial time and may need a compatible TensorFlow environment. Running cells creates local training artifacts, excluded by .gitignore.

## Reproducibility limitations

The notebook preserves outputs from a Kaggle run but not a fully pinned environment or all training artifacts. Hardware, library versions, seeds, dataset provenance, and the documented preprocessing leakage affect reproducibility. The sanitized notebook was not re-executed, and its updated data-path setup was not runtime-tested. Results are saved original-run metrics, not a fresh reproduction.

## Portfolio case study

[ECG Arrhythmia Classification — Imbalanced Multi-Model Study](https://ai-portfolio-nine-sigma.vercel.app/projects/ecg-arrhythmia-classification)
