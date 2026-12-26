# UPI Fraud Detection

![CI](https://github.com/Ratan-Upadhyay/upi-fraud-detection/actions/workflows/ci.yml/badge.svg)

Checks a UPI payment before the money leaves and decides: **allow**, **ask again** or **hold**. It covers the full path: features, model, decision limits, API, demo page and monitoring.

![Demo page with a held payment and the reasons](images/demo.png)

> The data is made up: 24,198 payments of 700 users in 91 days, with 198 fraud payments. Real fraud is messier, so expect lower numbers on real data.

## Results

Tested on June, which was not used for training or for choosing the limits. The fraud team can review 20 alerts per day.

| Method | Fraud found | Fraud amount found | Real fraud per 100 alerts | PR AUC |
|---|---|---|---|---|
| Largest amounts | 37.1% | 84.2% | 3.8 | 0.114 |
| Simple rules | 67.7% | 92.8% | 7.0 | 0.411 |
| **XGBoost** | **91.9%** | **97.6%** | **9.5** | **0.775** |

![Precision and recall of the three methods](images/precision_recall.png)

Even the best method sends about 90 honest payments for every 100 alerts. That is why most alerts only ask the customer again, and only the riskiest four or so per day are held.

## How it works

```mermaid
flowchart LR
    P[Payment] --> F[Features from the user's past]
    H[(History)] --> F
    F --> M[XGBoost]
    M --> D{Limits}
    D --> A[Allow]
    D --> Q[Ask again]
    D --> W[Hold for a person]
    P -- completed --> H
```

- **Only the past counts.** A payment is compared with what the user did before it. A test cuts off the future and checks that no feature changes.
- **Same numbers in training and live.** The API computes features one payment at a time. A test compares them with the training features for all 24,198 payments.
- **Limits from separate weeks.** Training uses 1 April to 15 May, the limits come from 16 to 31 May, and the test is June.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m fraud.train
uvicorn fraud.api:app
```

Open http://127.0.0.1:8000 for the demo page or http://127.0.0.1:8000/docs for the API.

| Command | Use |
|---|---|
| `python -m fraud.train` | Train, choose the limits, print the results |
| `python -m fraud.monitor` | Compare June with the training weeks |
| `pip install -r requirements-dev.txt && python -m pytest` | Run the tests |

The monitor reports a change in `amount_vs_usual` and `first_time_payee`. This is a cold start: in April the history of every user is still empty. A real system would start with older payments.

See the [model card](MODEL_CARD.md) for the limits of the model.
