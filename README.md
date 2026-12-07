# Cash and Liquidity Forecasting with Time-Series Foundation Models

**AI in Financial Services, Project 10.** Anwar Gashaw (ID: GSR/8817/18). MSc in Artificial Intelligence, School of Information Technology and Engineering, Addis Ababa University. Instructor: Natnael Argaw (PhD).

This project asks a question banks face when they plan ATM cash: **is a zero-shot time-series foundation model good enough, and when does fine-tuning pay off?** It answers it on the NN5 dataset of daily withdrawals from 111 UK ATMs. Chronos-Bolt and Chronos-2 are compared zero-shot and fine-tuned against tuned AutoETS, AutoARIMA and global LightGBM baselines. Evaluation uses forward-in-time rolling origins, reports MASE and sMAPE by horizon, and adds a newsvendor stock-out cost model.

## Live dashboard

**[Open the ATM Cash Planner](https://cashandliquidityforecastingwithtime-seriesfoundationmodels-ta3.streamlit.app/)** (Streamlit Community Cloud). It has 8 pages: Overview, Case studies (10 one-click scenarios, including two live Chronos runs), Cash planner, Leaderboard, Fine-tuning, Responsible AI, Live lab and About. Every chart has a Chart | Table switch. To run it locally: `streamlit run app/streamlit_app.py`. If the app has been idle, Streamlit may need about a minute to wake it up.

## Key results

Test set: 3 rolling origins × 56 days × 111 ATMs. Stock-out cost is newsvendor cost per unit of demand at under/over cost ratio 9:1, using the 0.9 quantile.

| Model | MASE | sMAPE (%) | MASE week 1 | Stock-out cost | Stock-out rate |
|---|---|---|---|---|---|
| Seasonal naive | 1.218 | 28.87 | 0.931 | 0.965 | 3.1% |
| AutoETS | 1.088 | 25.08 | 0.863 | 0.623 | 10.3% |
| AutoARIMA | 1.068 | 24.94 | 0.826 | 0.631 | 9.8% |
| **LightGBM (tuned)** | **0.799** | **19.61** | **0.841** | **0.438** | **12.7%** |
| Chronos-Bolt-Base ZS | 0.995 | 23.21 | 0.824 | 0.592 | 8.8% |
| Chronos-Bolt-Small FT | 0.958 | 22.33 | 0.783 | 0.569 | 12.6% |
| Chronos-2 ZS | 0.891 | 21.29 | 0.776 | 0.490 | 11.1% |
| Chronos-2 ZS + calendar | 0.862 | 20.65 | 0.747 | 0.470 | 11.9% |
| Chronos-2 FT | 0.918 | 21.62 | 0.761 | 0.517 | 9.7% |
| Chronos-2 FT (LoRA) | 0.910 | 21.52 | 0.754 | 0.508 | 12.3% |
| Chronos-2 FT + calendar | 0.887 | 21.00 | 0.743 | 0.490 | 9.6% |

**Is zero-shot good enough?**
- **Short horizons: yes.** Zero-shot Chronos-2 with calendar covariates beats every classical baseline. In the first week Chronos-2 leads every other model: MASE 0.747 zero-shot and 0.743 fine-tuned, both with calendar covariates, against 0.841 for LightGBM.
- **2 to 8 weeks: no.** A tuned global LightGBM with calendar features is significantly better (ΔMASE 0.063, 95% CI [0.044, 0.081]; better on 84% of ATMs) and has the lowest stock-out cost.

**When does fine-tuning pay off?**
- **Chronos-Bolt:** fine-tuning helps (1.002 → 0.958, better on 89% of ATMs). It helps most for ATMs that the zero-shot model forecasts badly.
- **Chronos-2:** fine-tuning helped on ordinary days but **hurt** around Christmas (MASE 2.45 against 2.05). LoRA (rank 8, 1% of the weights, 4 CPU-minutes) gives 0.910 overall: the same pattern with milder damage (Christmas 2.35). The validation window contained no holidays, so it could not detect this. Holiday-aware validation is therefore essential before fine-tuning is trusted.

**Robustness.** Under a 14-day data outage or a five-fold entry error, the foundation models lose only 1–6% MASE. LightGBM loses 15–22%.

**Caveat.** Chronos-2's pre-training corpus includes NN5, so its zero-shot numbers may be optimistic. Chronos-Bolt is uncontaminated. The full analysis is in `report/report.pdf` (4 pages) and `report/technical_documentation.pdf`.

## Repository layout

```
.
├── README.md                 this file
├── requirements.txt          pinned package versions
├── run_all.ps1               reproduces every result, table, figure and the PDFs
├── configs/experiments.yaml  all experiment settings in one place (documentation)
├── src/                      library code
│   ├── config.py             paths, evaluation protocol, cost model, seeds
│   ├── data.py               download, missing-value policy, causal imputation, calendar
│   ├── metrics.py            MASE, sMAPE, wQL, coverage, newsvendor cost, bootstrap
│   ├── baselines.py          seasonal naive, AutoETS, AutoARIMA (statsforecast)
│   ├── gbm.py                global direct multi-horizon LightGBM features
│   ├── chronos_models.py     Chronos-Bolt / Chronos-2 zero-shot wrappers
│   ├── bolt_finetune.py      leakage-free fine-tuning loop for Chronos-Bolt
│   ├── evaluation.py         evaluator shared by the analysis scripts
│   ├── store.py              common forecast file format
│   └── plotting.py           figure style
├── scripts/                  one script per pipeline stage (run in order)
│   ├── 01_prepare_data.py    download + data profile + overview figure
│   ├── 02_baselines.py       classical baselines, refitted at every origin
│   ├── 03_lightgbm.py        tuned LightGBM (validation-selected, frozen) + SHAP
│   ├── 04_chronos_zeroshot.py  zero-shot TSFMs, size / context / covariate ablations
│   ├── 05_chronos_finetune.py  Chronos-2 fine-tuning (full, LoRA, covariates, step ablation)
│   ├── 05b_bolt_finetune.py    Chronos-Bolt fine-tuning (contamination-free arm)
│   ├── 06_evaluate.py        main tables, horizon table, significance, cost, calibration
│   ├── 07_error_analysis.py  segments, ATM groups, service parity, FT-gain analysis
│   ├── 08_robustness.py      outage / spike / sparse-data robustness test
│   ├── 09_figures.py         report figures (and copies tables into report/)
│   ├── 10_timing.py          latency benchmark on an idle machine
│   └── demo.py               5-minute live demo (cash-loading plan for one ATM)
├── tests/test_leakage.py     checks that no future data leaks into features, windows or fine-tuning
├── data/raw/                 NN5 parquet (downloaded automatically)
├── results/
│   ├── forecasts/            every model's quantile forecasts (.npz)
│   ├── tables/               CSV and LaTeX result tables
│   ├── figures/              PDF and PNG figures
│   └── log_*.txt             console logs of the runs reported in the paper
├── models/                   saved LightGBM models (fine-tuned TSFM checkpoints are git-ignored)
├── report/
│   ├── report.tex / report.pdf                     4-page submission report with model card
│   ├── technical_documentation.tex / .pdf          full documentation of every stage
│   ├── slides.tex / slides.pdf                     5-minute demo slides
│   ├── sections/, tables/, figures/, references.bib
└── references/README.md      datasets, models, libraries and papers used
```

## Setup

Tested on Windows 10 with Python 3.10, CPU only (8 cores, 8 GB RAM). No GPU is needed.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The NN5 data (about 200 KB) and the pretrained Chronos checkpoints (about 1.6 GB in total) download automatically from the Hugging Face Hub the first time they are needed.

## Reproducing the results

Run the whole pipeline (about 4 to 5 hours on CPU):

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Or run stage by stage from the project root:

```powershell
python scripts/01_prepare_data.py        # data + profile
python scripts/02_baselines.py           # seasonal naive, AutoETS, AutoARIMA
python scripts/03_lightgbm.py            # tuned LightGBM
python scripts/04_chronos_zeroshot.py    # zero-shot Chronos models and ablations
python scripts/05_chronos_finetune.py tune  --mode full --lr 1e-5 --steps 150
python scripts/05_chronos_finetune.py final --mode full --lr 1e-5 --steps 100
python scripts/05_chronos_finetune.py tune  --mode lora --lr 1e-4 --steps 150
python scripts/05_chronos_finetune.py final --mode lora --lr 1e-4 --steps 25
python scripts/05b_bolt_finetune.py   tune  --lr 1e-4 --steps 200
python scripts/05b_bolt_finetune.py   final --lr 1e-4 --steps 100
python scripts/06_evaluate.py
python scripts/07_error_analysis.py
python scripts/08_robustness.py
python scripts/09_figures.py
python scripts/10_timing.py
python -m pytest -q tests                # leakage tests
```

`run_all.ps1` contains the exact step counts selected on the validation window.

Live demo (a timed 5-minute presenter script with expected outputs is in [DEMO.md](DEMO.md)):

```powershell
python scripts/demo.py --atm NN5-042 --origin 1 --ratio 9
```

Compile the documents (from `report/`):

```powershell
latexmk -pdf report.tex
latexmk -pdf technical_documentation.tex
latexmk -pdf slides.tex
```

## Evaluation protocol (summary)

| Window | Dates | Use |
|---|---|---|
| History | 1996-03-18 to 1997-10-05 | training |
| Validation | 1997-10-06 to 1997-11-30 | hyper-parameters, fine-tuning steps |
| Test origin 1 | 1997-12-01 to 1998-01-25 | test (includes Christmas) |
| Test origin 2 | 1998-01-26 to 1998-03-22 | test |
| Test origin 3 | 1998-03-23 to 1998-05-17 | test (Easter, May bank holiday) |

- **Learned models are frozen.** LightGBM and the fine-tuned models are trained once on data before 1997-12-01 and then used unchanged for all three test windows.
- **Local models are refitted.** Statistical models are refitted at each origin. Zero-shot models condition on the history before each origin.
- **No random splits are used anywhere.**
- **Missing demand is excluded from scoring.** Zeros and missing values are treated as unobserved (censored) demand and never scored.

## Reproducibility

- Every random seed is fixed in `src/config.py` (`SEED = 42`): Python, NumPy, PyTorch, LightGBM (`deterministic=True`), the fine-tuning samplers and the bootstrap.
- Package versions are pinned in `requirements.txt`.
- All forecasts behind the reported numbers are stored in `results/forecasts/`. `scripts/06`–`09` regenerate every table and figure from them without retraining.
- CPU fine-tuning is deterministic up to floating-point non-associativity in multi-threaded PyTorch kernels, so re-runs can differ in the third decimal of MASE.

## Use of AI assistants

The code, experiments and documentation were produced with the help of an AI coding assistant (Claude). The student reviewed the design, checked every reported number against the stored outputs, and remains responsible for all code and claims. See Section "Use of AI assistants" in the report.

## License and data

- **Code:** MIT.
- **NN5:** the dataset of the NN5 forecasting competition (Crone, 2008), redistributed through the Monash archive and the `autogluon/chronos_datasets` collection.
- **Chronos models:** Apache-2.0 (Amazon).
