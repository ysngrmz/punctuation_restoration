# Automatic Punctuation Restoration for Turkish Text

This repository contains the experimental code and evaluation results for automatic punctuation restoration (APR) in Turkish text. The study compares pretrained Transformer models and BERT-based architectures and investigates how corpus size affects punctuation restoration performance.

Punctuation restoration is formulated as a token classification task. Given unpunctuated text, the model predicts whether each word should be followed by a comma, period, question mark, or no punctuation.

## Repository structure

```text
.
├── README.md
├── data/
│   └── TR_ABS_dummy.csv
└── models/
    ├── apr_statistical_analysis.py
    ├── run_debug.sh
    ├── first_1k_for_test/
    ├── first_20k/
    ├── first_50k/
    ├── first_100k/
    ├── first_150k/
    ├── first_200k/
    └── first_250k/
```

Each experiment directory contains its own `punc_restor_full_pipeline.py`, SLURM submission scripts, dataset statistics, selected hyperparameters, model evaluation results, and figures. Training also generates model checkpoints and prediction files; these are not included in the distributed experiment archive.

## Dataset availability

The complete Turkish abstract dataset used in this study is hosted on Hugging Face:

**[TR Dizin Abstract Dataset](https://huggingface.co/datasets/ysngrmz/tr_dizin_abstract)**

The full dataset is not included in the GitHub repository. Instead, `data/TR_ABS_dummy.csv` contains the first 100 samples of the corpus and is provided for inspection and reference.

To reproduce the experiments:

1. Download the full dataset from the Hugging Face repository linked above.
2. If necessary, export or convert the downloaded data to a UTF-8 encoded, single-column CSV without a header, preserving the original sample order.
3. Save the resulting file as `data/TR_ABS.csv` in the local repository.

The training scripts expect `data/TR_ABS.csv` by default. Text containing commas or other CSV delimiters must be properly quoted. The dummy file is not sufficient to reproduce the reported experiments and is not loaded automatically by the training scripts.

## Experimental setup

The corpus is processed in the following steps:

1. Remove missing entries and normalize whitespace.
2. Retain text entries longer than 30 characters.
3. Extract punctuation labels from the ends of whitespace-separated words and remove the corresponding target punctuation.
4. Tokenize text using the tokenizer associated with each model, with a maximum sequence length of 128.
5. Assign labels to the first subword of each word; exclude special tokens, padding, and subsequent subwords from metric calculation and loss using label ID `-100`.
6. Split each corpus into approximately 70% training, 10% validation, and 20% test data using random seed 42.

The four target labels are:

| Label | ID | Description |
| --- | ---: | --- |
| O | 0 | No target punctuation |
| COMMA | 1 | Comma (,) |
| PERIOD | 2 | Period (.) |
| QUESTION | 3 | Question mark (?) |

For example, the text `Merhaba, nasılsınız?` is represented by the words `Merhaba nasılsınız` and the labels `COMMA QUESTION`.

### Corpus sizes

Experiments use successive prefixes of the same input corpus. The following sample counts are reported in the included dataset statistics files.

| Experiment | Training | Validation | Test | Optuna trials per model |
| --- | ---: | ---: | ---: | ---: |
| 1k (development test) | 699 | 100 | 201 | 2 |
| 20k | 13,999 | 2,000 | 4,001 | 5 |
| 50k | 34,999 | 5,000 | 10,001 | 5 |
| 100k | 69,999 | 10,000 | 20,001 | 5 |
| 150k | 104,999 | 15,000 | 30,001 | 5 |
| 200k | 139,999 | 20,000 | 40,001 | 5 |
| 250k | 174,999 | 25,000 | 50,001 | 5 |

The six main experiments evaluate the same 13 models. The 1k development experiment additionally includes BERT-FNet and uses a smaller hyperparameter search. As the corpus prefixes overlap, comparisons across sizes should not be treated as independent replications.

## Models

### Pretrained Transformer models

| Model | Hugging Face checkpoint |
| --- | --- |
| Turkish BERT | `dbmdz/bert-base-turkish-cased` |
| Multilingual BERT | `bert-base-multilingual-cased` |
| XLM-RoBERTa | `xlm-roberta-base` |
| Multilingual DistilBERT | `distilbert-base-multilingual-cased` |
| ELECTRA | `google/electra-base-discriminator` |
| DeBERTa-v3 | `microsoft/deberta-v3-base` |
| ALBERT | `albert-base-v2` |
| BERT-base | `bert-base-uncased` |

### Custom architectures

The custom architectures use Turkish BERT as the base encoder.

| Model | Architecture |
| --- | --- |
| SPT-TR | BERT with a sigmoid-based gating mechanism |
| BERT-BiLSTM | BERT with a bidirectional LSTM layer |
| BERT-CNN | BERT with a one-dimensional convolutional layer |
| BERT-Transformer | BERT with additional Transformer encoder layers |
| BERT-CNN-LSTM | BERT with convolutional and bidirectional LSTM layers |

BERT-FNet, a Fourier-transform-based variant, is registered only in the 1k development experiment.

## Installation

A Python environment with PyTorch, Hugging Face Transformers and Datasets, Optuna, and the scientific Python libraries is required. A CUDA-capable GPU is recommended for the training experiments, particularly at larger corpus sizes. Pretrained checkpoints must be accessible locally or downloadable from Hugging Face.

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`.

Install PyTorch for the CPU or CUDA version appropriate to your hardware, then install the remaining dependencies:

```bash
python -m pip install torch
python -m pip install "transformers>=4.40,<4.46" datasets accelerate sentencepiece protobuf
python -m pip install numpy pandas scikit-learn "seaborn>=0.13" matplotlib optuna "scipy>=1.10" pillow
```

These commands are a suggested starting environment, not a record of the exact package versions used in the original experiments. The Transformers range is chosen for the existing Trainer and TrainingArguments interfaces. For GPU-specific PyTorch installation, see [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Running the experiments

Before training, download and prepare the full dataset as described in the [Dataset availability](#dataset-availability) section. Run the training script from inside the desired experiment directory so that the relative dataset path and output directories resolve correctly.

For an initial development run:

```bash
cd models/first_1k_for_test
python punc_restor_full_pipeline.py
```

For the largest experiment, start from the repository root:

```bash
cd models/first_250k
python punc_restor_full_pipeline.py
```

Use the corresponding directory for other corpus sizes. The number of input rows is defined through `nrows` in each training script, and parameters such as `DATA_PATH`, `TEST_SIZE`, `VAL_SIZE`, and `N_TRIAL_OPTUNA` can be modified in that script.

Training writes results into the experiment directory, replacing files of the same name. Preserve the included results separately before rerunning an experiment if you need them for comparison.

### Hyperparameter optimization

Optuna maximizes weighted F1 on the validation set. The search space for the six main experiments is:

| Hyperparameter | Search space |
| --- | --- |
| Learning rate | 1e-5 to 5e-5 (log scale) |
| Batch size | 8, 16, or 32 |
| Epochs | 2 to 6 |
| Weight decay | 0.0 to 0.1 |
| Warm-up ratio | 0.0 to 0.2 |

The 1k development experiment uses batch sizes of 16 or 32. After optimization, the model is initialized again and trained using the selected hyperparameters. The script evaluates the final training run on the test set at each epoch and once more after training; the final reported metrics are obtained from the post-training test evaluation.

### SLURM / TRUBA

The experiment directories include `run_debug.sh` and `run_akya.sh` for submission to the TRUBA HPC environment. From the relevant experiment directory:

```bash
sbatch run_debug.sh
# or
sbatch run_akya.sh
```

These scripts reference the `apps/truba-ai/gpu-2024.0` module and TRUBA-specific partitions and GPU constraints. Adjust those settings to match the target cluster. The scripts are not required for local execution.

## Evaluation and generated outputs

The training pipeline reports accuracy, weighted precision, weighted recall, and weighted F1. All four label classes, including `O`, are included in the weighted metrics. The statistical analysis script can additionally derive macro F1, punctuation-only macro F1, and class-level metrics from verified confusion matrices.

| File or directory | Contents |
| --- | --- |
| `dataset_statistics.txt` | Corpus size, word counts, target punctuation counts, partition sizes, and label distributions |
| `best_hyperparameters.json` | Selected hyperparameters for each model |
| `all_models_results.csv` | Test metrics and evaluation runtime information |
| `Running_Inf.txt` | Log of models processed by the pipeline |
| `visuals/` | Confusion matrices, label distribution, radar plots, and model comparison charts |
| `saved_models/` | Model checkpoints and tokenizers generated by training |
| `predictions/` | JSON predictions generated by training for documents whose saved label and token counts match |

## Statistical analysis

The script `models/apr_statistical_analysis.py` analyzes existing experiment results without training models or performing inference. It requires NumPy, pandas, and SciPy.

From the repository root, run:

```bash
cd models
python apr_statistical_analysis.py --single-dir first_250k --single-size 250000 --out statistical_results_250k
```

To compare the six main experiments (20k–250k), use the following command from the same directory:

```bash
python -c "import apr_statistical_analysis as a; a.SCALES.pop(1000); a.main()" --root . --out statistical_results
```

The command excludes the 1k development experiment in memory because it contains 14 models, whereas the analysis script validates an exact set of 13. Running the original script across all seven folders without this adjustment raises a model-set validation error. The original script and experiment files are not modified by the command above.

### Optional confusion matrix analysis

Macro F1 and per-class metrics require the full confusion matrices. The analysis script supports manually verified counts supplied through `--matrix-csv` or optical character recognition (OCR) of the supplied confusion matrix images.

To use OCR, install the Tesseract command-line executable and ensure it is available on your PATH. With Pillow also installed, run:

```bash
python apr_statistical_analysis.py --single-dir first_250k --single-size 250000 --out statistical_results_250k_ocr --ocr
```

For manual validation, supply a CSV with the columns:

```text
nominal_corpus_size,model_id,true_label,O,COMMA,PERIOD,QUESTION
```

Each model and size must have four labeled rows, with actual labels as rows and predicted labels as columns. Pass the CSV path using `--matrix-csv`.

The script checks reconstructed matrix metrics against the original result CSV. Review `matrix_audit.csv` before using macro F1 or per-class metrics. Failed or unverified matrices are excluded.

### Statistical outputs

The analysis generates consolidated result tables, dataset split summaries, selected hyperparameters, weighted F1 by corpus size, incremental performance gains, model rankings, and descriptive Spearman and Kendall correlations. Validated confusion matrices produce additional macro F1 and per-class metric tables.

The ranking summary also reports Kendall's W descriptively. The optional `--nominal-tests` flag enables diagnostic Friedman and Nemenyi p-values. These should not be interpreted as confirmatory evidence without independent blocks and appropriate inferential assumptions.

## Reproducibility notes

- Dataset splits are based on the original input order and a fixed splitting seed. Preserve input ordering and preprocessing to reproduce the same splits.
- Tokenization and truncation can result in different evaluated word positions across tokenizers.
- Exact numerical reproduction may depend on library versions, hardware, pretrained model revisions, and random initialization. The training code does not fully pin all sources of randomness or dependency versions.
- The full dataset is available on [Hugging Face](https://huggingface.co/datasets/ysngrmz/tr_dizin_abstract); only the first 100 samples are included in GitHub. Use the full dataset, preserving the original sample order, to reproduce the reported results.
