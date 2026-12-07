# 5-minute demo script

**Project 10:** Cash and liquidity forecasting with time-series foundation models
**Presenter:** Anwar Gashaw (ID: GSR/8817/18)

## Before you start

- Open `report/slides.pdf` full screen.
- Open the live dashboard in a browser tab: https://cashandliquidityforecastingwithtime-seriesfoundationmodels-ta3.streamlit.app/ (open it a few minutes early so the app is awake). **Case studies** shows each scenario below in one click.
- Have a PowerShell terminal open in the project folder.
- Run the demo command once beforehand, so the Chronos weights are cached and the live run takes about 17 seconds.

---

## 0:00–0:45 · The problem (slides 1–2)

> "Every day a bank must decide how much cash to load into each ATM. Load too little and the machine runs dry: customers are turned away and an emergency cash-in-transit run is needed. Load too much and money sits idle, insured and earning nothing.
>
> This is the **Payments** job of finance, with a link to **Risk** through liquidity. In the course's task map it is 'signals and forecasting', where the state-of-the-art family is time-series foundation models.
>
> My question: **is a zero-shot foundation model good enough, and when does fine-tuning pay off?**"

Point at the formula on slide 2:

> "A stock-out costs nine times more than a unit of idle cash. The newsvendor solution is to load the **0.9 quantile**, so I need probabilistic forecasts, not just a point forecast."

## 0:45–1:30 · Data and protocol (slide 3)

> "The data is NN5: 111 UK ATMs, 791 days of withdrawals.
>
> - Zero or missing days mean the machine was empty or broken. That is censored demand (challenge C3), so those days are never scored.
> - There are no random splits. One validation window is used for model selection, then three forward-in-time test windows of 56 days each.
> - Trained models are frozen before the first test day, and six automated tests check for leakage."

## 1:30–2:30 · Results (slide 4)

> "Ten models over three test windows:
>
> - Zero-shot Chronos-2 with calendar covariates beats ARIMA without any training: MASE 0.862 against 1.068.
> - In the **first week** Chronos-2 is the best model: 0.747 zero-shot and 0.743 fine-tuned, against 0.841 for LightGBM.
> - **Over eight weeks**, a tuned global LightGBM with calendar features wins: MASE 0.799, the lowest stock-out cost at 0.438, and better on 84% of ATMs. The difference is significant."

## 2:30–3:30 · Live demo (terminal)

Run:

```powershell
python scripts/demo.py --atm NN5-042 --origin 1 --ratio 9
```

> "This is the planner's view for one ATM on 1 December 1997. Four models produce the 0.9-quantile loading plan for the next week, in about 17 seconds on a laptop CPU."

Expected output (week 1):

| Model | Cost per unit of demand | Stock-out days |
|---|---|---|
| AutoETS | 0.536 | 0/7 |
| Chronos-Bolt zero-shot | 0.645 | 0/7 |
| Chronos-Bolt fine-tuned | 0.550 | 0/7 |
| Chronos-2 fine-tuned | 0.565 | 0/7 |

> "No stock-outs. In an ordinary week every model loads safely. Now the four weeks that include Christmas:"

```powershell
python scripts/demo.py --atm NN5-042 --origin 1 --ratio 9 --days 28
```

| Model | Cost | Stock-out days |
|---|---|---|
| AutoETS | 1.227 | 5/28 |
| Chronos-Bolt zero-shot | 1.123 | 5/28 |
| Chronos-Bolt fine-tuned | 1.258 | 6/28 |
| Chronos-2 fine-tuned | 0.930 | 4/28 |

Show `results/figures/demo_NN5-042.png`:

> "Look at the week before Christmas: demand jumps to about 60, and no model sees it coming. **Christmas is where the money is lost.** That leads to the main finding."

## 3:30–4:20 · When does fine-tuning pay off? (slide 5)

> "On the validation window fine-tuning looked decisive: Chronos-2 improved from 0.844 to 0.777.
>
> - On the test set it **paid off for Chronos-Bolt**: 1.002 to 0.958, better on 89% of ATMs.
> - It **did not pay off for Chronos-2**: 0.891 to 0.918. It is better on normal days but much worse at Christmas, 2.45 against 2.05.
> - LoRA, which updates 1% of the weights and trains in 4 minutes instead of 25, shows the same pattern with milder damage: 0.910 overall, 2.35 at Christmas.
>
> The reason is that my validation window contained no holiday. Model selection rewarded fitting ordinary weeks and could not see the model forgetting rare events.
>
> **Lesson:** fine-tune when the base model lacks domain skill, and validate on a window that contains the events that matter."

## 4:20–5:00 · Responsible AI and close (slides 6–7)

> "How could it fail, who would notice, and what then?
>
> - A rare event that is not in the history, such as a holiday shift or a strike, makes the model under-load. The ATM runs dry and customers notice first.
> - Mitigations: holiday overrides, monitoring the stock-out rate against the 10% target, and a fallback model.
>
> Other checks:
> - **Calibration:** LightGBM's 0.9 quantile under-covers, so it needs recalibration.
> - **Service parity:** the stock-out rate gap across ATM volume groups is at most 3.2 points.
> - **Robustness:** foundation models lose only 1–6% under data outages; LightGBM loses 15–22%.
>
> **Answer:** zero-shot is good enough to replace classical models and for the first week. A tuned GBM is still the best eight-week planner. Fine-tuning pays off only when validation covers the events that matter.
>
> Everything is reproducible from the public repository with fixed seeds. Thank you."

---

## If something goes wrong live

- **No internet / slow first run:** show the stored figure `results/figures/demo_NN5-042.png` and the tables above.
- **Asked "is Chronos-2 cheating on NN5?":** "Its pre-training corpus includes NN5. That is why I also report Chronos-Bolt, which never saw NN5, and ran a context-length probe. With less than a year of context, Chronos-2's Christmas error is 2.8, as bad as models that never saw the data. So it reads last year's Christmas from the context rather than recalling it."
- **Asked "why not TimesFM?":** "The card allows Chronos or TimesFM. Chronos-Bolt gives a contamination-free arm, and Chronos-2 supports calendar covariates and has an official fine-tuning API."
