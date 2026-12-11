# Causal Attention Masking (CaMA)

## Project scope
We would like to develop a method to utilize transformers for scalable causal discovery, building on previous methods for differentiable discovery of the underlying causal graph from observational and interventional data. The goal is to learn a sparse attention mask that restricts our transformer-based model and corresponds to the causal graph of the underlying system.

## Claim
We have developed a scalable transformer-based method for causal discovery that is able to scale to large networks while discovering the causal graph accurately when interventional data is available. Our main innovation is the use of a sigmoid-attention based gradient estimator that estimates the gradient for a specific edge while sampling only one graph. 

## Evidence
Full details, setup and reproduction steps are in [`CaMA/synthetic/README.md`](CaMA/synthetic/README.md).

**Metric.** Structural Hamming distance (SHD) measures the number of edge flips, removals, or additions needed to go from the learned graph to the true DAG (lower is better, a reversed edge costs 1, `CaMA/model/metrics.py`). We also report precision and recall of directed edges. The learned graph is the last graph epoch's edges with γ > 0 (edge existence parameter) and θ > 0 (edge direction parameter).

**Data.** Synthetic, from the DCDI generator: 5 graph types (Erdős–Rényi with expected degree 1, 2, 4; scale-free with 1 or 2 parents per new node) × 3 noise / mechanism models (linear Gaussian, additive nonlinear (GP) Gaussian, neural network) × 10 / 50 / 100 / 500 nodes (10 / 5 / 5 / 5 random DAGs each), 1000 × nodes samples, with a perfect intervention on every node (shifted to N(2, 1)). 375 datasets in total.

**Compared against.** ENCO, PACER, PACER-analytic, DCDI, GIES, IGSP (Gaussian CI tests) and IGSP (RCIT), on the same 375 datasets. These represent SOTA causal discovery methods (ENCO, PACER) and standard baselines. For proper comparison, we tuned a λ for SOTA methods in the same way as our data by using a λ sweep on held-out data (50 nodes, different seed).

**Runs so far.** All 375 CaMA runs are done. Mean SHD per node size, averaged over the 5 graphs × 3 noise models (runs finished / attempted in parentheses; "–" means the method did not finish in 6 h or ran out of memory):

| Method | 10 nodes | 50 | 100 | 500 |
|---|---|---|---|---|
| **CaMA** | **2.1** (150/150) | **19.6** (75/75) | **32.1** (75/75) | **188.8** (75/75) |
| ENCO | 5.8 (150/150) | 36.3 (75/75) | 73.3 (75/75) | – |
| PACER | 4.3 (150/150) | 46.5 (75/75) | 128.5 (75/75) | 8729.3 (75/75) |
| PACER-analytic | 12.1 (150/150) | 78.8 (75/75) | 172.3 (75/75) | 1006.1 (75/75) |
| DCDI | 5.4 (150/150) | 41.1 (75/75) | – | – |
| GIES | 12.8 (150/150) | 230.6 (75/75) | 681.9 (75/75) | 8466.8 (72/75) |
| IGSP (Gaussian tests) | 12.3 (150/150) | 161.8 (75/75) | 405.1 (75/75) | 2406.9 (50/60) |
| IGSP (RCIT) | 6.2 (150/150) | 373.4 (75/75) | 1962.5 (75/75) | – |

CaMA's precision / recall: 0.98 / 0.94 (10 nodes), 0.94 / 0.91 (50), 0.97 / 0.91 (100), 0.95 / 0.88 (500). CaMA had the lowest mean SHD at every size, and it is the only method besides PACER and PACER-analytic that finished all 500-node runs. Runtime on the lab GPUs: 1–3 min per job up to 100 nodes, about 53 min at 500 nodes.

**Local check.** A 10-node example run (`CaMA/synthetic/example_run/`) reproduces the cluster results on a laptop CPU. It uses the cluster's copy of the first `e1_erdos` 10-node DAG for each noise model (`CaMA/synthetic/example_data/`). `run_cama.sh` runs both phases of CaMA with the sweep's settings (~2–6 min per noise model), and `run_baselines.sh` runs the seven baselines with the settings their cluster runs used. Each run passes if its SHD is within 2 of the cluster's SHD on the same DAG. Last CaMA run (2026-12-10): SHD 1 for linear (cluster 0; one extra edge, from CPU vs GPU arithmetic), 0 for ANM and 0 for NN (both the same as the cluster), so all three passed.

## Limits
We have developed a method for scalable causal discovery from large-scale interventional data. Our synthetic data demonstrates that our method reliably discovers the ground-truth causal graph in synthetic settings, but we do not have the proper validation for real-world settings with more complex noise distributions and sparse data. For example, our one-layer transformer may be too simple to model real-world settings. Additionally, our model requires single-node interventions for all the nodes, which can be unrealistic. These limitations are not specific to our causal discovery method; the gap between synthetic and real-world datasets has been well-established in causal discovery literature. Real-world settings also come with the challenge that we lack the proper validation metrics: there is no ground-truth graph to compare to and any metric is just an approximation. 

## Provenance
I wrote everything but the evidence. I had Claude fill in the evidence and read through to make that the section was correct. The scope and aim predates the course as well as the previous approaches that we tried. However, the current method and set of validation results was done this semester during this course. 

## What's next
I want to explore the potential applications of our method. While we would like to discover gene regulatory networks from real-world biological datsets, our limits largely prevent this application. Therefore, I would like to apply our method to interpret single-cell foundation models (scFMs): understanding what relationships they learn and whether these relationships make biological sense. This interpretation is important as scFMs are quite limited, often failing to beat simple baselines at the perturbation-prediction task. Therefore, it is crucial to determine what interactions these scFMs learn and whether these interactions are "correct". 