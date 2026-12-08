# ImmuDef

![Workflow](./process.svg)

## Project: `A deep representation learning method for quantitative immune defense function evaluation and its clinical applications`

`run_immudef_score.py` computes the Defense Immune Score and the immune status of one or more RNA-seq samples from their raw gene counts.
It is a re-implementation in Python (no R needed) of the complete computation of the analysis notebooks, without plotting and
without the training data or the 1e6 generated samples:

```
read counts -> ssGSEA of the MSigDB C7 gene sets -> 2,814 immune features on the 0-1 scale
            -> Defense Immune Score of the 619 immune features -> latent coordinates (x, y) of the Beta-VAE
            -> Defense Immune Score in the latent space (DImmuScore) -> immune status (4 classes)
```

A single sample takes about 6 seconds (2 seconds of computation).

# Requirements

## Scoring pipeline (`run_immudef_score.py`)

- Python 3.10 with the packages of `requirements_score.txt` (numpy 2.0.1, pandas 2.2.3, scipy 1.15.2, scikit-learn 1.6.1, PyYAML 6.0.2,
  torch 2.7.1, joblib 1.4.2, xgboost 3.0.0). A GPU is not needed.
- The Beta-VAE: `Data/anneal_betaFalse_anneal_steps20000enc512_128_32_lr0.0001_bs16_beta0.1.pth` (in the repository).
- The three classifiers are only needed with `--ensemble`; they are not part of the repository. Put `svm_model.pkl`, `log_reg_model.pkl`,
  `xgb_model.pkl` and `label_encoder.pkl` into `models/`, or point to their folder with `--classifiers-dir`.
- The reference tables in `reference/` (gene sets, ID mapping, divisors, feature ranges, calibration) are part of the repository.

## R script and training scripts

- Python 3.10: scikit-learn 1.2.2, numpy 1.23.5, pandas 1.5.3, pytorch 2.0.1
- R 4.3.2: getopt 1.20.4, tidyverse 2.0.0, GSVA 1.50.1, clusterProfiler 4.10.1, msigdbr 7.5.1

# DImmuScore calculation

This script implements the complete computational workflow for deriving the DImmuScore, from the counts of a single sample.

## Usage

```
python run_immudef_score.py --input sample_counts.csv --divisor-call HIV --outdir results/sample
```

To try it with the count table that comes with the repository (70 samples of the HBV cohort, genes x samples):

```
python run_immudef_score.py --input Data/SRP318559.csv --divisor-call HBV --outdir results/SRP318559
```

| Argument | Meaning |
|---|---|
| `--input` | the count table (see below) |
| `--outdir` | output folder; it must not contain results yet, nothing is overwritten (`--overwrite` allows it) |
| `--divisor-call` | ssGSEA divisor of a historical `gsva()` call (default `Control`) |
| `--divisor-value` | an ssGSEA divisor given as a number |
| `--divisor-auto` | the (max - min) of this batch as the divisor, as `gsva()` does for a cohort |
| `--orgdb` | org.Hs.eg.db version of the ID mapping with `--divisor-value` / `--divisor-auto` (3.16.0 or 3.18.0) |
| `--latent` | `sample` (default, as in the notebooks) or `mu` (deterministic), see below |
| `--seed` | seed of the random draw of the latent coordinates (default 42) |
| `--device` | `auto` / `cuda` / `cpu` |
| `--orientation` | `auto` (default), `sample_x_gene` or `gene_x_sample` |
| `--ensemble` | also predict the 9 classes with the three classifiers |
| `--classifiers-dir` | folder with the four classifier files |
| `--calibration` | another calibration file (default `reference/calibration.json`, or `calibration_mu.json` with `--latent mu`) |
| `--allow-non-integer` | score counts that are not integers (with a warning) |
| `--raw-es` | also write the unnormalised enrichment scores |
| `--config` | a YAML file with the same settings (default: `config/single_sample.yaml`) |

`scripts\run_score_example.bat` and `scripts\run_tests.bat` are Windows batch files for the same commands.

### Input

A count table with raw read counts of human genes (HGNC symbols): `.csv` (comma separated) or `.tsv` / `.txt` (tab separated).

- rows = samples, first column = sample name (a `Disease Group` column is ignored), or
- rows = genes, first column = gene symbol (the input format of `Data/Rscript_ssGSEA.R`); a single sample is a two-column table.

The layout is recognised automatically. The table has to contain the same 60,286 genes as the count table of the training data
(`reference/gene_columns.txt`), which is the case for counts of the same annotation; the column order does not matter.

### Output

| File | Content |
|---|---|
| `immudef_scores.csv` | one row per sample: `Defense_Immune_Score_619`, `Features_outside_0_1`, `x`, `y`, `x_scaled`, `y_scaled`, `DImmuScore`, `Immune_Status` |
| `ssgsea_scores.csv` | ssGSEA of all 5,219 gene sets (samples x gene sets) |
| `ssgsea_features_scaled.csv` | the 2,814 immune features on the 0-1 scale, the input of the Beta-VAE |
| `summary.txt` | the parameters, warnings and notes of the run |

`Features_outside_0_1` is the number of the 2,814 features that lie outside [0, 1]; it is 0 for the samples of the training data.
With `--ensemble`, `SVM`, `Logistic`, `XGBoost` and the mean probability of the 9 classes are added.

## The computation

1. **ssGSEA.** Genes are mapped from symbols to Entrez IDs (org.Hs.eg.db, the first ID of each symbol) and scored against the C7 gene sets
   of msigdbr 7.5.1 with repeated entries kept, with the same core as `gsva(method = "ssgsea", kcdf = "Poisson")`. The enrichment score
   ES of a sample only depends on its own counts. The normalised score is ES divided by a divisor, see the next section.
2. **Immune features.** The 2,814 selected gene sets are put on the 0-1 scale of the training data with (x - lo) / (hi - lo)
   (`reference/feature_scale.csv`).
3. **Defense Immune Score** (`Defense_Immune_Score_619`), from the 619 immune features: d = sum|reference - sample| / sum|reference|
   with the median of the healthy controls as reference; the score is 1 + d when sum|sample| >= sum|reference| and 1 - d otherwise.
4. **Latent coordinates.** The Beta-VAE encodes the 619 features into (x, y), which are scaled to [0, 1] with the range of the training samples.
5. **DImmuScore.** The Defense Immune Score in the latent space (named `Defense Immune Score` in the analysis notebooks): 1 + dist when y of the
   sample is not below y of the reference point and 1 - dist otherwise, where dist is the cosine distance to the reference point, the median
   of the generated healthy controls. It lies in [-1, 3].
6. **Immune status.** Immunodeficiency, Immunocompromised, Immunocompetent or Immunoactive, by three thresholds of the DImmuScore taken from the
   ROC curves of the training data (`reference/calibration.json`).

The reference point, the range of the coordinates and the thresholds are fixed parameters of the calibration files, so the training data
and the 1e6 generated samples are not needed. `run_immudef.py` and `DImmunScore/` keep the earlier code, which rebuilds them from those files.

## The ssGSEA divisor

GSVA divides the enrichment scores of all samples and all gene sets of one `gsva()` call by a single (max - min). The training data were
scored in 12 such calls, one per disease group, and the immune features of a sample are only on the scale of the training data when the
divisor of the call of its disease group is used. **The scores depend strongly on it**: the feature ranges of step 2 are narrow, so a small
change of the divisor moves many features. In 11 samples of the training data, one from every call:

| Divisor | Samples whose immune status differs from the one with the divisor of their own call |
|---|---|
| divisor x 0.97 or x 1.03 | 3 of 11 and 8 of 11 |
| divisor x 0.94 or x 1.06 | 6 of 11 and 10 of 11 |
| the divisor of the call `Control` for every sample | 6 of 11 |

So choose the divisor as follows:

| The sample is | Use |
|---|---|
| of one of the disease groups of the training data | `--divisor-call` with its call (table below) |
| a healthy control | `--divisor-call Control` |
| a cohort scored as one batch of about 100 samples or more | `--divisor-auto`: the same as `gsva()` on the cohort. The whole historical `Bacterial` cohort gives exactly the divisor of its call; 50 of its samples give a divisor 1.4% lower and another immune status for 15 of them |
| anything else | there is no divisor that makes the scores comparable with the training data |

| Call | Disease group | Samples | Divisor (max - min) | org.Hs.eg.db |
|---|---|---|---|---|
| Control | Control | 368 | 31642.278214 | 3.16.0 |
| COVID_call1 | COVID | 517 | 33693.547281 | 3.16.0 |
| COVID_call2 | COVID | 47 | 33442.556718 | 3.16.0 |
| HIV | HIV (AIDS) | 391 | 34222.410045 | 3.16.0 |
| Sepsis_call1 | Sepsis | 254 | 32357.201086 | 3.16.0 |
| Sepsis_call2 | Sepsis | 292 | 32009.787430 | 3.16.0 |
| TB | TB | 525 | 30838.494187 | 3.16.0 |
| Virus | Virus | 362 | 32538.162789 | 3.16.0 |
| Bacterial | Bacterium | 114 | 32144.654383 | 3.16.0 |
| Candidaemia | Candida | 207 | 32179.619417 | 3.16.0 |
| Candidaemia_pit | Candida, validation cohort | 114 | 32707.147578 | 3.18.0 |
| HBV | HBV | 125 | 29819.387758 | 3.18.0 |

COVID-19 and Sepsis were scored in two batches with slightly different divisors. The (max - min) of a single sample (21,000 to 28,000) is far
below these values, so `--divisor-auto` needs at least two samples and warns for batches of fewer than 50.
`summary.txt` always states the divisor and its distance to the nearest historical call.

## The latent coordinates are a random draw

With `--latent sample` (default) the coordinates are drawn from the Beta-VAE as in the notebooks: N(mu, sigma^2), with sigma up to about 0.2.
The seed fixes the draw, but it depends on the device and on how many samples are scored in one call, so the DImmuScore of a sample varies
a little between runs. Measured on the training data: scoring a sample alone against scoring it inside its training batch changes the
DImmuScore by at most 0.0013 (in the 11 samples) and the immune status of 5 of 80 samples; a complete calibration with another seed
changes the status of 13 to 14% of the training samples. The three thresholds lie close together (0.9755, 0.9999, 1.0101).

`--latent mu` uses the mean mu of the Beta-VAE instead. It is deterministic (the same result alone or in a batch, on the GPU or the CPU, to 1e-7)
and switches to `reference/calibration_mu.json`, whose reference point and thresholds were made for the mean coordinates; its numbers are not
those of the notebooks (the immune status of 8% of the training samples differs).

## How the results were verified

The pipeline reproduces the training data. 11 samples, one from every historical call, were written as single-sample count tables and scored
with `--divisor-call` of their call:

| Quantity | Difference from the training data |
|---|---|
| ssGSEA of the 5,219 gene sets | at most 1.1e-16 (the archived GSVA scores) |
| the 2,814 immune features | at most 5.1e-14 for 9 samples; one TB sample differs in 3 features and one Virus sample in 1 |
| `Defense_Immune_Score_619` | at most 2.2e-15 |
| `DImmuScore`, `--latent mu` | at most 9.1e-8; the same immune status for all 11 samples |
| `DImmuScore`, `--latent sample` | at most 0.0013; the same immune status for all 11 samples |

Gene x sample tables (.csv and .tsv), a `Disease Group` column and shuffled gene columns give identical results. The whole `Bacterial`
call (114 samples) scored with `--divisor-auto` gives exactly the divisor of the call and the same results as `--divisor-call Bacterial`.
The example above, `Data/SRP318559.csv` with `--divisor-call HBV`, gives the immune status of the training data for all 70 samples
(`--latent mu`); 67 of them are reproduced in all 2,814 features.

## Notes

- **Replaced values of the training data.** In the training data, values more than 4 standard deviations from the mean of their group were
  replaced by KNN-imputed values. A new sample has no group, so its own values are kept; this is why a few features of the TB and the Virus
  sample above differ. Most training samples have no replaced value, a few have many: for `SRR13081280` 2,773 of the 2,814 features were
  imputed, and scored from its own counts its `Defense_Immune_Score_619` is -0.66 against 0.61 in the training data.
- **Quality check.** A warning is written when the `Defense_Immune_Score_619` of a sample lies outside the range of the training samples
  (0.168 to 1.310). Check the divisor and the input in that case; the immune status of such a sample is not reliable.
- **L1 or cosine distance.** DImmuScore uses the cosine distance in the latent space, as the analysis notebooks do; the older
  `DImmunScore/score_caculator.py` uses the L1 distance.
- **Unit tests**: `python -m pytest tests -p no:cacheprovider -q` (16 tests; they need the VAE of `Data/` and the reference tables).

# 🧬 ssGSEA Immune Pathway Enrichment Analysis (C7 Gene Sets)

This R script performs **single-sample Gene Set Enrichment Analysis (ssGSEA)** using the **MSigDB C7 immunologic signature gene sets**. It takes a gene expression matrix as input and outputs enrichment scores for each sample across all C7 pathways.

## 📦 Required R Packages

Make sure the following packages are installed: `getopt`, `tidyverse`, `GSVA`, `clusterProfiler`, `msigdbr`, `org.Hs.eg.db` (versions under Requirements).

> ⚠️ **Note**: This script only supports **human (Homo sapiens)** data due to the use of `org.Hs.eg.db`.

## 📁 Input Format

### ✅ Requirements
- **File type**: CSV (comma-separated)
- **Rows**: Genes (using official **HGNC gene symbols**, e.g., `TP53`, `CD3D`)
- **Columns**: Samples
- **Values**: Expression values  
  - Use **raw counts** (e.g., from RNA-seq) → script uses `kcdf="Poisson"`  

## Usage
Example (`input.csv`):
```bash
Rscript Rscript_ssGSEA.R -i input_file.csv -o output_file.csv
```

The script is `Data/Rscript_ssGSEA.R`; its output is the ssGSEA of all C7 gene sets (samples x gene sets). `run_immudef_score.py` computes the
same ssGSEA in Python, and adds the steps up to the DImmuScore: `--divisor-auto` corresponds to the divisor of this script (the range of the whole
cohort), `--divisor-call` puts a sample on the scale of the training data.

# Beta-VAE Training Script

This script trains a Beta-VAE model on single-cell RNA sequencing data. Below are the instructions for running this script.

## Prerequisites

Make sure you have the following dependencies installed:

```bash
pip install torch numpy scikit-learn json argparse
```
## Training Model

```bash
python train_model_paras_combine.py
```

The scripts are in `QImmuDef_VAE/` (`vae.py` holds the `BetaVAE` class and the training functions). The model of the scoring pipeline,
`Data/anneal_betaFalse_anneal_steps20000enc512_128_32_lr0.0001_bs16_beta0.1.pth`, is the one trained with these settings and `beta = 0.1`.

# Repository layout

```
run_immudef_score.py            scoring pipeline: counts -> ssGSEA -> immune features -> Defense Immune Score -> latent coordinates -> DImmuScore
immudef/                        counts.py, ssgsea.py, scoring.py, defense_score.py, models.py, vae_model.py, config.py, pipeline.py, cli.py
config/single_sample.yaml       the settings of the scoring pipeline with their defaults
reference/                      C7_msigdbr_7.5.1_entrez_repeated.gmt          the 5,219 gene sets, 1,118,964 entries
                                org.Hs.eg.db_3.16.0 / 3.18.0_symbol_entrez_all_pairs.tsv   SYMBOL -> ENTREZID
                                gene_columns.txt                             the 60,286 genes of the training count table
                                gsva_call_ranges.csv                          the 12 historical calls and their divisors
                                feature_scale.csv                             the 2,814 immune features and their range
                                calibration.json, calibration_mu.json         reference point and thresholds (sample / mu)
scripts/, tests/                batch files and the unit tests
requirements_score.txt
Data/                           Rscript_ssGSEA.R, SRP318559.csv (counts of 70 samples of the HBV cohort), the Beta-VAE (Data/*.pth),
                                data/ (archived ssGSEA of the training groups), params/ (feature lists and parameters of the feature selection)
QImmuDef_VAE/                   Beta-VAE definition and training scripts
ensemble_learning/              submodels.py (trains the three classifiers and saves svm_model.pkl, log_reg_model.pkl, xgb_model.pkl,
                                label_encoder.pkl; the paths of its training data are hard-coded), ensemble_models.py (the ensemble prediction)
feature_selection_methods/     feature selection and normalisation methods of the original analysis
DImmunScore/, run_immudef.py   earlier scoring scripts: they need the training data and the 1e6 generated samples, which are not part of the repository
```

### Citation
A Deep Representation Learning Method for Quantitative Immune Defense Function Evaluation and Its Clinical Applications
Zhen-Lin Tan, Tao Luo, Yu Lin, Xiao-Jun Wu, Wen-Kang Shen, Jie Chen, Qian Lei, An-Yuan Guo
https://doi.org/10.1002/advs.202515929
