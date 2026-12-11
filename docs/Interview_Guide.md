# FinGraph interview guide

**30-second pitch:** I developed an AI-assisted retrospective AML benchmark on 203,769 Bitcoin transactions, comparing six architectures and four feature sets. I executed the experiments locally, tuned XGBoost and GraphSAGE, and combined their risk scores. The hybrid achieved 0.9186 test ROC-AUC and reduced false alerts by 44.96% versus tuned XGBoost at respective frozen thresholds, with five fewer illicit detections. Its AP was effectively tied with XGBoost.

| Question | Answer |
|---|---|
| Why chronological split? | Avoid random mixing of historical and future snapshots; train 1–29, validation 30–34, test 35–49. |
| Why unknown nodes? | Graph context only; no supervised target or evaluation. |
| Why AP? | Precision-recall ranking performance is particularly informative with rare positives. AP depends on prevalence. |
| GCN versus SAGE versus GAT? | Degree-normalized aggregation, separate self/neighbour transformations, learned attention weights respectively. |
| What did you engineer? | Degrees, directional ratios, log transforms, neighbour degrees, PageRank and reverse PageRank, source/sink/hub indicators. |
| Why hybrid? | Different model errors; validation selected 81:19 score fusion. |
| Did the hybrid win? | Highest validation AP, not highest test AP. Random Forest led test AP. Paired bootstrap interval for hybrid minus tuned XGB crosses zero. |
| Why threshold 0.728327? | Maximizes validation F1 for the selected fusion; frozen before testing. |
| What is detection lift? | Precision at budget divided by labelled population prevalence; 13.82x at 5% budget. |
| Why not 99% AP on CV? | That was validation, not final chronological testing. |
| What does SHAP show? | Contribution to raw XGBoost margin; 92.9% local attribution magnitude, 7.1% engineered. Not causal. |
| What does GNNExplainer show? | Optimized feature/edge masks for selected predictions; three examples, not general proof of fidelity. |
| Is this real-time AML? | No. Full snapshots and dataset transformations may use unavailable future information; unknown labels limit operational estimates. |
| How is deployment lightweight? | Streamlit loads saved aggregate results, no GPU training or live inference; optional authorized local exports. |
| What next? | Drift monitoring, rolling validation, calibration, prospective data, feature-only neural controls. |

## Suggested CV bullets

- Developed a hybrid XGBoost–GraphSAGE AML framework across 203K+ Bitcoin transactions and 234K+ graph edges, benchmarking 24 configurations and tuning with 35 Optuna trials.
- Achieved 0.919 chronological test ROC-AUC and 0.778 AP; reduced false-positive alerts by 45% versus tuned XGBoost at respective frozen thresholds, with five fewer illicit detections.
- Implemented TreeSHAP, GNNExplainer, snapshot bootstrap and budget-constrained analysis; achieved 89.8% precision at a 5% investigation budget on labelled test transactions.

Only add a live deployment claim after deployment succeeds. Be ready to explain and reproduce AI-assisted code.
