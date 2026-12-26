# Model card: UPI fraud check

| Field | Content |
|---|---|
| Purpose | Rank payments for an extra check. Not for blocking accounts automatically |
| Model | XGBoost, 300 trees of depth 3, nine features |
| Data | 24,198 made-up payments, April to June 2026, 700 users |
| Test result | June: 57 of 62 fraud payments among the 20 riskiest per day |
| Weak points | Fraud with older accounts and normal amounts, and users without history |
| Fairness | Not checked. The data has no age or region. Compare false alarms per group before real use |
| Privacy | No names or phone numbers |
| Monitoring | Alerts per day, share of real fraud in the alerts, change of the features |
