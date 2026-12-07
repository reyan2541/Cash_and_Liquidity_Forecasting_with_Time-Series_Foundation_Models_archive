# Reproduce every result, table and figure of the report (CPU, about 4-5 hours).
# Run from the project root:  powershell -ExecutionPolicy Bypass -File run_all.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONHASHSEED = "42"

python scripts/01_prepare_data.py
python scripts/02_baselines.py
python scripts/03_lightgbm.py
python scripts/04_chronos_zeroshot.py

# Fine-tuning: phase 1 = select steps on the validation window, phase 2 = refit at the first test origin
python scripts/05_chronos_finetune.py tune  --mode full --lr 1e-5 --steps 150 --eval-every 25
python scripts/05_chronos_finetune.py tune  --mode lora --lr 1e-4 --steps 150 --eval-every 25
python scripts/05b_bolt_finetune.py   tune  --lr 1e-5 --steps 200 --eval-every 25
python scripts/05b_bolt_finetune.py   tune  --lr 1e-4 --steps 200 --eval-every 25
# step counts selected on the validation window (results/tables/ft_curve_*.csv)
python scripts/05_chronos_finetune.py final --mode full --lr 1e-5 --steps 100
python scripts/05_chronos_finetune.py final --mode full --lr 1e-5 --steps 100 --cov
python scripts/05_chronos_finetune.py final --mode full --lr 1e-5 --steps 25 --name chronos2_ft_s25
python scripts/05_chronos_finetune.py final --mode lora --lr 1e-4 --steps 25
python scripts/05b_bolt_finetune.py   final --lr 1e-4 --steps 100

python scripts/06_evaluate.py
python scripts/07_error_analysis.py
python scripts/08_robustness.py
python scripts/09_figures.py
python scripts/10_timing.py
python scripts/09_figures.py   # copies the timing table into report/tables
python -m pytest -q tests

# Report
Push-Location report
latexmk -pdf -interaction=nonstopmode report.tex
latexmk -pdf -interaction=nonstopmode technical_documentation.tex
latexmk -pdf -interaction=nonstopmode slides.tex
Pop-Location
