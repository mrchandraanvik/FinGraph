# FinGraph | Financial Crime Intelligence

A retrospective AML research framework combining XGBoost and GraphSAGE on the Elliptic Bitcoin transaction benchmark. Includes an executed research notebook (selected record-level outputs withheld), comparative experiments and an interactive Streamlit research demonstrator.

## Results on unseen chronological snapshots

| Model | AP | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Hybrid | .7784 | .9186 | .7731 | .8538 | .7064 |
| Tuned XGBoost | .7784 | .9213 | .7365 | .7639 | .7110 |
| Tuned GraphSAGE | .6721 | .8990 | .6556 | .7171 | .6039 |
| Random Forest | .7814 | .9045 | .7820 | .8621 | .7156 |

The validation-selected hybrid uses 81% XGBoost and 19% GraphSAGE, with a frozen threshold of 0.728327. At respective validation-selected thresholds it generated 131 versus 238 false alerts for tuned XGBoost (44.96% fewer), while detecting five fewer illicit transactions. At an identical 5% investigation budget it detected 749 versus 735 illicit transactions. Paired snapshot bootstrap AP difference interval: [-.015892, .008709]; no reliable superiority in AP was established.

## Architecture

```mermaid
flowchart TD
 A[Elliptic transaction snapshots] --> B[93 local attributes + 20 structural features]
 A --> C[93 local attributes + graph edges]
 B --> D[XGBoost]
 C --> E[GraphSAGE]
 D -->|81%| F[Weighted score fusion]
 E -->|19%| F
 F --> G[Validation-selected threshold]
 G --> H[Retrospective AML analysis]
```

203,769 nodes; 234,355 directed edges; 49 snapshots. Train 1–29, validation 30–34, test 35–49. Unknown labels participate in graph context but not supervised loss or evaluation. 24 initial configurations across six architectures; 35 Optuna trials. Train-only scaling and frozen thresholds. TreeSHAP and GNNExplainer explain the component models.

![Temporal and operational analysis](assets/temporal_aml_analysis.png)

## Run the application

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Public mode uses aggregate benchmark results, not live inference. Transaction Explorer and Graph Intelligence accept authorized local exports for interactive record-level exploration. The score-fusion demo is illustrative. Do not upload confidential data to a public hosted instance.

## Reproduce research

Download the [original Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) under its own terms. Place the three `elliptic_txs_*.csv` files next to the notebook. Install `requirements-training.txt` and compatible CUDA-enabled [PyTorch](https://pytorch.org/get-started/locally/) and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). Original environment: Python 3.13.5, PyTorch 2.11.0+cu128, PyG 2.8.1, XGBoost 3.1.3, RTX 4050. Execute notebook sequentially. Fixed seeds do not guarantee bitwise GPU reproducibility.

## Limitations and responsible use

AP drops substantially after snapshot 42; the test prevalence differs from validation. Complete snapshot information and original dataset transformations may contain information unavailable prospectively. The dataset has incomplete labels, and the scores are uncalibrated. No matched neural feature-only control was performed. The benchmark is not proof of criminal conduct or a production screening system. Random Forest achieved the highest observed test AP; do not tune retrospectively on the test set.

## Data and publishing

Dataset licence is reported as CC BY-NC-ND 4.0; verify the original terms before redistribution. The public package excludes original CSVs, individual predictions, graph-case exports and weights as a conservative precaution. Selected notebook record-level outputs are removed; aggregate research results are retained. The private package contains the original executed notebook and local artifacts. Do not publish the private package without checking permissions. No dataset rights are granted by this repository.

## References

- Weber et al. (2019), [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591).
- Hamilton et al. (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216).
- Ying et al. (2019), [GNNExplainer](https://arxiv.org/abs/1903.03894).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).

AI-assisted development; experiments executed locally. Live deployment URL to be added after deployment.
