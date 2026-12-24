# Multimodal Project
## Does pretraining help when an input is unreliable?

The original lab stays in `multimodal_fusion_lab_student.ipynb` with its existing outputs. Each new notebook runs from a fresh kernel. The three experiments share the generator, encoders, splits, validation protocol and CLIP cache.

### First run

Unzip the entire folder and open a terminal in `Multimodal_Project`. Use a Python 3.11 environment with enough disk space for PyTorch and CLIP. On macOS or Linux, for example,

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py --quick
```

With a compatible existing environment, the last command is sufficient. On Windows activate the environment using `.venv\Scripts\activate`. The first feature extraction needs internet access unless the OpenAI ViT-B/32 weights are already cached. Weights and precomputed results are excluded from this archive. The baseline works without CLIP. The original notebook assumes a Jupyter environment. The runner provides display and plotting support outside Jupyter.

### Reproduce the full study

```bash
python run_all.py --full
```

The runner reads the notebook cells and executes each notebook in a separate Python process. It leaves all source notebooks intact. The four notebooks contain plain Python. If adding magics, shell commands or widgets later, use a Jupyter executor instead. Only run code you trust.

| Command | Scope |
|---|---|
| `python run_all.py` | Same as quick mode. Runs the baseline smoke test and all three short hypothesis experiments. |
| `python run_all.py --full` | All original TP cells, then the three full hypothesis experiments |
| `python run_all.py --only baseline --full` | Only the original lab, including its original sweeps |
| `python run_all.py --only H2 --quick` | Just H2. Substitute H1 or H3 to select another experiment. |

For interactive work open a hypothesis notebook and run all its cells. Set `QUICK = False` in the first code cell to do the main study. The CLI overrides that value. Run from the project directory so that Python can import the local modules. No need to run the lab or H1 before H2 or H3.

### Where to work

| File | Role |
|---|---|
| `multimodal_gen.py` | Shared generator with batched rendering, five caption templates, split, corruption, and visualization functions |
| `models.py` | TP image CNN, text encoder, concatenation + MLP, CLIP projections and residual adapters |
| `training.py` | Paired initialization, reproducible minibatch order, modality masks, validation and evaluation |
| `utils.py` | Scenario E splits, frozen CLIP extraction and cache, corruption conditions, summary tables and figures |
| `multimodal_fusion_lab_student.ipynb` | Original lab and its existing baseline experiments |
| `02_H1_Robustness.ipynb` | Scratch vs. frozen CLIP under image noise and incorrect captions. Includes a left/right zero-shot proxy. |
| `03_H2_Missing_Modalities.ipynb` | For each encoder family, compare training with and without modality dropout under missing input. |
| `04_H3_Light_Adaptation.ipynb` | Frozen CLIP vs. residual adapters on cached embeddings, under the same corruptions as H1 |

The supplied generator defaults to **224 × 224**. Its four modalities are `img`, `sig`, `tab` and `text`. Both uploaded source files keep their code. Their filenames in this project omit the upload suffix `(4)` so that the original import works.

**Running the original baseline.** The TP notebook imports all four modalities, but its original numerical feature dictionary and CNN registry only support image, signal and tabular data. When executing this notebook, `run_all.py` selects those three inputs for the legacy models in the runner's own namespace. The generator still produces all four modalities and keeps 224 × 224 images. Running the baseline directly with Run All can raise a missing text encoder or feature error. Use the runner for the legacy lab. H1–H3 run independently and use the original images and captions.

### Protocol and interpretation

| Setting | Quick | Full H1–H3 |
|---|---:|---:|
| Examples | 100 | 5,000 |
| Train / validation / test | 60 / 20 / 20 | 3,000 / 1,000 / 1,000 |
| Training seeds | 0 | 0, 1, 2 |
| Epochs per run | 10 | 12 |
| Batch size | 16 | 16 |
| Rows in scores.csv for H1 / H2 / H3 | 18 / 36 / 18 | 54 / 108 / 54 |

Quick mode checks code only. Its baseline path loads the lab's definitions and runs a two-epoch smoke test on 100 full-resolution samples. Full mode preserves the baseline notebook's own settings, including its original sample sizes and sample-efficiency sweep. The table above applies only to the new notebooks. The lab has its own scenarios and metrics.

- Data, split and corruption seeds are fixed across the three experiments. The reported sample SD reflects training randomness only. With one seed, SD is undefined. The AdamW learning rate is 0.003 with weight decay 0.0001. Choose the lowest clean validation loss. The test set is for evaluation.
- Both image and caption encode the same noisy position in scenario E. The clean reference uses its sign. The all-modality oracle in the lab has access to other observations. The zero-shot left/right prompt is a spatial proxy for a noisy latent sign.
- H1 and H3 add noise using the generator's noise scale or substitute a different valid caption. The four nonzero levels are 0.25, 0.50, 0.75 and 1.00. The primary comparison averages the first two levels within each seed. The two axes measure different quantities.
- H2 uses 0.30 dropout per branch during training, retaining at least one branch. At inference, one branch is zeroed after projection on 25%, 50%, 75% or 100% of rows. The primary comparison averages 50% and 100% missing within each seed. H2 holds the labels and the other modality fixed.
- H3 trains a 512 → 16 → 512 residual adapter per modality before the usual projections. The frozen backbone is unchanged. Trainable parameter counts differ between systems. H1 and H3 use matched initial control weights and identical data.
- Accuracy drop = clean accuracy minus test accuracy in percentage points. Paired benefit = control drop minus candidate drop. Inspect clean accuracy and predicted class counts alongside the benefit. A constant classifier can have zero drop. Results depend on the synthetic benchmark and the chosen architectures.

### Outputs

- `embeddings/` stores content-keyed NumPy arrays reusable across notebooks. Delete the cache or change its version string if you change the backbone or preprocessing. Pixel perturbations are encoded again. Caption changes reuse the same five vectors.
- `results/{quick,full}/{baseline,H1,H2,H3}/` contains run logs from the CLI. Hypothesis outputs include the configuration, validation history, trainable parameter counts, timing, clean references, raw scores, mean and SD, and paired comparisons. The baseline runner exports displayed tables and plots. Extraction times on a cache hit measure loading only. A first miss includes model loading.
- `figures/{quick,full}/{baseline,H1,H2,H3}/` contains PNGs. Repeating the same mode replaces corresponding files. Keep copies before changing settings.
- The original full TP includes a 10,000-example sweep, flattened 224 × 224 features and large prediction batches. This can take substantial RAM and time. On a limited machine, run each hypothesis with `python run_all.py --only H1 --full` and repeat for H2 and H3 to skip the legacy sweeps. The model heads and scratch models train on CPU. CUDA accelerates CLIP extraction when available. Budget several GB of RAM for full-resolution data. Run notebooks separately if memory is limited.

### Submission

The supplied hypotheses and settings are proposed experiments. State your hypotheses before running the main study. Report the actual measurements, limitations and any changes. Declare AI coding assistance as requested in the brief. Each group should write its own analysis and interpretation.
