# Sources used in this project

The full bibliography, with BibTeX entries, is in `report/references.bib`.

## Dataset
- **NN5 daily ATM cash withdrawals.** S. F. Crone (2008), NN5 Forecasting Competition, Lancaster University.
  - Copy used here: `autogluon/chronos_datasets`, file `nn5/train-00000-of-00001.parquet` on the Hugging Face Hub (111 series × 791 days, missing values retained).
  - Also available in the Monash Time Series Forecasting Archive (Godahewa et al., NeurIPS Datasets & Benchmarks 2021).

## Pretrained models (Hugging Face Hub, Apache-2.0)
- `amazon/chronos-bolt-tiny`, `amazon/chronos-bolt-small`, `amazon/chronos-bolt-base`. Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024.
- `amazon/chronos-2`, `autogluon/chronos-2-small`. Ansari et al., *Chronos-2: From Univariate to Universal Forecasting*, arXiv:2510.15821, 2025.

## Libraries
- chronos-forecasting 2.3.2: Amazon Science, https://github.com/amazon-science/chronos-forecasting
- statsforecast 2.1.1: Nixtla, https://github.com/Nixtla/statsforecast
- LightGBM 4.7.0: Ke et al., NeurIPS 2017
- PyTorch 2.12, Hugging Face transformers 5.20, peft 0.21 (LoRA, Hu et al., ICLR 2022)
- NumPy, pandas, SciPy, matplotlib, scikit-learn

## Key papers
- **Metrics:**
  - Hyndman & Koehler (2006), MASE
  - Gneiting & Raftery (2007), proper scoring rules
- **Validation:**
  - Tashman (2000), rolling-origin evaluation
  - Bergmeir, Hyndman & Koo (2018), cross-validation for time series
- **Baselines:**
  - Hyndman et al. (2002), ETS
  - Hyndman & Khandakar (2008), auto ARIMA
  - Makridakis et al. (2022), M5 competition
- **ATM cash forecasting:**
  - Venkatesh et al. (2014), EJOR
  - Andrawis et al. (2011), IJF
  - Ben Taieb et al. (2012), ESWA
- **Decision model:** Khouja (1999), newsvendor problem
- **Responsible AI:**
  - Mitchell et al. (2019), model cards
  - Lundberg et al. (2020), TreeSHAP
- **Liquidity regulation:** Basel Committee on Banking Supervision (2008)
