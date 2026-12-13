<p align="center">
  <a href="https://github.com/Adhamabdelkader1/SCx61-mpi-ay7aga"><img alt="repo" src="https://img.shields.io/badge/repo-SCx61--mpi--ay7aga-1f3864"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Open MPI" src="https://img.shields.io/badge/Open%20MPI-4.1.4-E25A1C">
  <img alt="docker compose" src="https://img.shields.io/badge/docker%20compose-v2-2496ED?logo=docker&logoColor=white">
  <img alt="dataset" src="https://img.shields.io/badge/dataset-MNIST-4B5563">
</p>

<h1 align="center">Federated learning on non-IID MNIST, over a 3-node MPI cluster</h1>

<p align="center"><b>FedAvg of a digit classifier across five deliberately skewed clients on a Docker cluster, verified against a serial oracle to 1e-16, and measured across a Dirichlet α sweep from very skewed to IID.</b></p>

<p align="center">SCx61 Distributed Computing capstone · team <b>MPI Ay7aga</b> · BFCAI, Benha University · Fall 2026</p>

---

## Contents

- [What this is](#what-this-is)
- [Architecture](#architecture)
- [Results](#results)
  - [The distributed answer is the same answer](#the-distributed-answer-is-the-same-answer)
  - [What non-IID skew costs](#what-non-iid-skew-costs)
  - [FedProx: how far a proximal term closes the gap](#fedprox-how-far-a-proximal-term-closes-the-gap)
  - [Timing, honestly](#timing-honestly)
- [Quick start (no `make` required)](#quick-start-no-make-required)
- [Every stage, as a raw command](#every-stage-as-a-raw-command)
- [Where every number comes from](#where-every-number-comes-from)
- [Repository layout](#repository-layout)
- [Team and contributions](#team-and-contributions)
- [What we could not show, and why](#what-we-could-not-show-and-why)
- [Tech stack](#tech-stack)
- [Licence](#licence)
- [References](#references)

---

## What this is

Federated learning trains one model on data that never leaves the machine that
holds it. This project does that on 50 000 MNIST digits split so that **each
client's data is skewed**: at α = 0.05 a client is dominated by one or two
digits, at α = 1000 the split is effectively IID. Five clients train locally,
their models are averaged with FedAvg over MPI on the course's 3-node Docker
cluster, and the distributed result is proved to be the same model a single
process computes from the same shards.

The question the project answers is not "does it run" but **what does non-IID
skew cost**:

> Skewing the data costs **8.85 accuracy points** (92.52% → 83.67%) and **8.77
> macro-F1 points** (92.41% → 83.64%), and below α = 0.3 it stops being a
> question of speed at all: the run never reaches 90% inside 60 rounds.

Everything in this README is a measured number or a statement about the code in
this repository. [Where every number comes from](#where-every-number-comes-from)
maps each table to the file or command that produced it.

**The pieces:**

| | |
|---|---|
| **Model** | multinomial softmax regression, 784 × 10 weights + 10 biases = **7 850 parameters (63 KB)** — small enough that a whole model crosses the network in one MPI message |
| **Clients** | 5, one skewed shard of MNIST each; no client ever holds another client's rows |
| **Server** | rank 0, holds no training data: the test set, the global model, the participation schedule and the aggregation |
| **Cluster** | 3 Docker containers (`node0`, `node1`, `node2`), 2 MPI slots each, one image |
| **Partial participation** | `Comm.Split` rebuilds a communicator every round with only the selected clients; a client that is not selected gets `MPI.COMM_NULL` and skips the round |
| **Data** | 50 000 training rows, all 10 000 test rows, fetched and sha256-verified by `data/download.sh`, never committed |

---

## Architecture

![System architecture: three Docker nodes, one MPI server rank and five client ranks, FedAvg with Comm.Split](docs/architecture.png)

*Regenerate with `python3 docs/make_architecture.py`.*

Text fallback, for a terminal or a reader that cannot show the image:

```text
cluster: docker compose, one bridge network "clusternet" (embedded DNS, nodes reach each other by name)

node0  ├── rank 0  server   no training data · test set · global model · schedule · FedAvg
       ├── rank 1  client   shard 1, local SGD
       └── rank 2  client   shard 2, local SGD
node1  ├── rank 3  client   shard 3, local SGD
       └── rank 4  client   shard 4, local SGD
node2  ├── rank 5  client   shard 5, local SGD
       └── (second slot idle when only 5 clients are selected)

every round
  1. server selects a subset of clients (participation 0.8 by default)
  2. Comm.Split builds a communicator containing only server + selected clients
     a client that is not selected receives MPI.COMM_NULL and skips the round
  3. Bcast: the global model, 7 850 float64 = 63 KB
  4. each selected client runs local SGD on its own shard
  5. Reduce(SUM) of (n_k · θ_k, n_k)  ->  θ = Σ n_k·θ_k / Σ n_k
  6. the new global model is scored on the test set held by the server
```

**What crosses the network, per round:** the global model vector down (63 KB)
and `(n_k · θ_k, n_k)` up from each selected client. The 50 000 training images
never move: they are split once, by the server, with `Scatterv`, and each client
keeps its shard for the whole run.

**Why a bridge network and not host networking:** it gives the containers
Docker's embedded DNS, so `ssh node1` resolves by name and no IP address is
hard-coded anywhere in the repo.

---

## Results

### The distributed answer is the same answer

`tests/test_correctness.py` runs the same shards, the same participation
schedule, the same per-client seeds and the same weighted aggregation twice —
once in the **serial oracle** (`src/serial/fedavg_oracle.py`, one process) and
once **distributed** (`src/distributed/fedavg_mpi.py`, 1 server rank + 5 client
ranks). It prints `PASS` only if all three hold:

| Gate | Tolerance | Measured |
|---|---|---|
| max \|weight difference\| between the two final models | 1e-6 | **8.327e-17** |
| final accuracy difference | 0.5 pp | 0.0000 pp |

8.3e-17 is floating-point noise from summing the clients' contributions in a
different order. The two programs compute the same model.

The test now also requires the two macro-F1 scores to agree within 0.5 pp. That
third gate was added later, so the table above carries no F1 figure for it; run
`python3 tests/test_correctness.py` for the current numbers.

The comparison is against a **serial oracle**, not against centralized training:
centralized training is a different algorithm, so a difference there would not
tell you whether the distribution is correct. Centralized-vs-federated accuracy
is printed too, as information only, because that gap *is* the cost of
federation — the thing the extension measures.

### What non-IID skew costs

The extension. Seven arms, identical in everything except the split: 5 clients,
50 000 training rows, 10 000 test rows, 60 rounds, 2 local epochs,
participation 1.0, seed 42.

| Split | Final accuracy | Macro F1 | Rounds to 90% | Accuracy at round 5 |
|---|---|---|---|---|
| Dirichlet α = 0.05 (very skewed) | 83.67% | 83.64% | not reached in 60 | 68.11% |
| Dirichlet α = 0.1 | 88.29% | 87.98% | not reached in 60 | 83.69% |
| Dirichlet α = 0.3 | **90.80%** | 90.54% | 10 | 89.02% |
| Dirichlet α = 1 | 92.24% | 92.14% | 2 | 91.36% |
| Dirichlet α = 10 | 92.47% | 92.35% | 2 | 91.86% |
| Dirichlet α = 1000 (almost IID) | 92.51% | 92.40% | 1 | 91.73% |
| **IID split (every client holds all ten digits)** | **92.52%** | **92.41%** | 2 | 91.73% |

![Final accuracy, macro F1 and rounds to 90% versus the Dirichlet concentration alpha, with the explicit IID split as the right-hand point](docs/extension_noniid.png)

*Regenerate with `python3 benchmarks/plot_extension.py` from
`benchmarks/extension_results.csv`.*

Three things the table says:

1. **Skew costs accuracy, and the cost is not linear.** Between α = 0.3 and
   α = 1000 the curve is flat (90.80% → 92.51%). Below α = 0.3 it falls off a
   cliff: 88.29% at α = 0.1, 83.67% at α = 0.05.
2. **Skew costs rounds.** An IID run reaches 90% at round 2; α = 0.3 needs
   round 10 — about 5× the communication for the same place — and α ≤ 0.1 never
   gets there inside 60 rounds.
3. **The IID limit is a check, not a coincidence.** The explicit IID split and
   the Dirichlet α = 1000 arm land 0.01 pp apart, which is what a correct
   Dirichlet implementation must do as α → ∞.

Macro F1 is reported next to accuracy everywhere because accuracy is dominated
by the digits a skewed client happens to hold. Macro F1 is one F1 per digit,
`2·TP / (2·TP + FP + FN)`, averaged over the ten digits, so a model that quietly
gives up on the digits a client never held is visible. It tracks accuracy to
within 0.3 points on every arm and is always the lower of the two.

### FedProx: how far a proximal term closes the gap

`--mu` adds the FedProx proximal term to each client's local objective. Two arms
were measured with μ = 0.01:

| Arm | Accuracy | Macro F1 | Gain vs FedAvg |
|---|---|---|---|
| Dirichlet α = 0.05 + FedProx μ = 0.01 | 85.06% | 85.00% | **+1.39 pp** accuracy, **+1.36 pp** F1 |
| Dirichlet α = 0.1 + FedProx μ = 0.01 | 88.60% | 88.29% | +0.31 pp accuracy, +0.31 pp F1 |

It narrows the gap; it does not close it. 1.4 of the 8.9 points at α = 0.05 is a
real gain and nowhere near a fix.

### Timing, honestly

Three runs on one laptop (WSL2 + Docker Desktop) at the project's current
defaults, doing the same total work: 50 000 training rows, 10 000 test rows,
24 epochs of mini-batch SGD at batch 64 and learning rate 0.15; for the federated
runs, 8 rounds of 3 local epochs.

| Run | Final accuracy | Macro F1 | Training time | Data load |
|---|---|---|---|---|
| Serial centralized baseline (24 epochs) | 0.9251 | 0.9239 | 13.806 s | 1.617 s |
| Distributed, 5 clients, all ten digits per client (Dirichlet α = 1000) | 0.9214 | 0.9202 | 70.842 s | 5.316 s |
| Distributed, 5 clients, Dirichlet α = 0.5 (team preset) | 0.9079 | 0.9067 | 61.426 s | 5.628 s |

The serial baseline trains on all 50 000 rows in one process. The two distributed
rows are the same program and machine: 1 server rank, 5 client ranks, participation
0.8, 8 rounds of 3 local epochs, seed 42. Only the split changes. The `iid` arm
draws Dirichlet α = 1000, so every client holds all ten digits (shards 10 016 /
10 044 / 10 110 / 9 930 / 9 900 rows). The team preset `5class` draws α = 0.5, so
four of the five clients hold all ten digits and the fifth holds nine, digits 1 to
9 (shards 11 387 / 11 910 / 6 007 / 12 831 / 7 865 rows), still far from the
earlier fixed-class split where each client held two classes. Both splits cover the
50 000 rows exactly once, and the rank that was not selected in a round skipped it
with no collective and no hang.

**Distributing the work costs almost nothing in accuracy.** When every client holds
all ten digits the federated model lands 0.37 pp from the centralized baseline
(92.14% against 92.51%), so neither the MPI implementation nor distributing the
data costs meaningful accuracy. The 1.72 pp gap in the α = 0.5 row is the cost of
non-IID data, not of the implementation.

**On one laptop both distributed rows are slower, not faster, and we report it that
way: 4.45× at α = 0.5 and 5.13× at α = 1000.** The gap appears in both rows, so it
is distribution overhead and not a property of the split. Six MPI ranks share one
CPU, so there is no second machine to compute on, and each run also pays per-client
data loading (5.628 s and 5.316 s against 1.617 s), a model broadcast, update
gathering and a barrier every round, with six Python processes contending for the
same cores. A speedup needs the three containers on three separate machines.

Neither accuracy gap is a defect and neither is the PASS line: 0.37 pp is the cost
of averaging five local models instead of pooling the data, and the extra 1.35 pp in
the α = 0.5 row is the cost of non-IID shards. The correctness gate is the
oracle-vs-MPI check above (max weight difference 8.327e-17), not this comparison.

`benchmarks/run_benchmarks.sh` (1, 2 and 4 workers × 3 repetitions, median
training time per configuration, total work held constant) is the measurement
that answers the speedup question. **`benchmarks/results.csv` currently holds
only its header**: the sweep has not yet been run across three separate
machines, and a speedup table filled in any other way would be invented. Run
`bash benchmarks/run_benchmarks.sh` inside `node0` once the cluster is spread
over real hardware, then `python3 benchmarks/plot_speedup.py` for the chart.

---

## Quick start (no `make` required)

Requirements: Docker with the Compose v2 plugin, 8 GB RAM recommended (4 GB
floor), ~2 GB free disk, and `curl` (or `wget`) on the host for the dataset.
Tested on Linux and on Windows/WSL2 with Docker Desktop.

```bash
# 1. the code
git clone https://github.com/Adhamabdelkader1/SCx61-mpi-ay7aga.git
cd SCx61-mpi-ay7aga

# 2. build one image and start the three nodes
docker compose up -d --build
docker compose ps                     # wait until all three report (healthy)

# 3. MNIST, on the host: the repo is bind-mounted at the same path in every
#    container, so the cluster sees the files immediately (11 MB, sha256 checked)
bash data/download.sh

# 4. the serial baseline (one process, timed)
docker compose exec -u student -w /home/student/app node0 \
  python3 src/serial/train_centralized.py \
    --subset 50000 --test-subset 10000 --rounds 8 --local-epochs 3 --seed 42

# 5. the federated run over MPI: 1 server rank + 5 client ranks
docker compose exec -u student -w /home/student/app node0 \
  mpirun --hostfile src/distributed/hostfile -n 6 \
  python3 src/distributed/fedavg_mpi.py \
    --preset 5class --clients 5 --rounds 8 \
    --subset 50000 --test-subset 10000 \
    --participation 0.8 --local-epochs 3 --seed 42

# 6. the correctness gate: serial oracle vs distributed -> PASS / FAIL
docker compose exec -u student -w /home/student/app node0 \
  python3 tests/test_correctness.py

# 7. stop
docker compose down
```

Three details that cost people an afternoon if they are missed:

- **`-u student` is required.** Open MPI refuses to run as root, and the
  container's default user for `docker compose exec` is root.
- **`-w /home/student/app`** puts you in the bind-mounted repo. `mpirun` must be
  launched from inside a node, never from the host shell.
- **`data/download.sh` runs on the host**, not in a container: it is a plain
  `curl` + `sha256sum` script, and the result appears in the containers through
  the bind mount.

No internet at the venue? The committed sample slice runs the whole path:

```bash
docker compose exec -u student -w /home/student/app node0 \
  python3 src/distributed/fedavg_mpi.py --sample --clients 5 --rounds 3
```

The sample is 500 training rows: it proves the plumbing, not the accuracy.

If your machine does have `make`, every step above has a target —
`make up`, `make data`, `make run`, `make run-dist`, `make test`,
`make extension`, `make down` — and `make help` lists them all.

---

## Every stage, as a raw command

| Stage | Command (inside `node0`, as `student`) |
|---|---|
| Serial baseline, timed | `python3 src/serial/train_centralized.py --subset 50000 --test-subset 10000 --rounds 8 --local-epochs 3 --seed 42` |
| Federated run, team preset | `mpirun --hostfile src/distributed/hostfile -n 6 python3 src/distributed/fedavg_mpi.py --preset 5class --clients 5 --rounds 8 --participation 0.8` |
| Near-IID reference (`preset iid` = Dirichlet α = 1000, 2 local epochs) | `mpirun --hostfile src/distributed/hostfile -n 6 python3 src/distributed/fedavg_mpi.py --preset iid --clients 5 --rounds 8` |
| Explicit IID split | `mpirun --hostfile src/distributed/hostfile -n 6 python3 src/distributed/fedavg_mpi.py --partition iid --clients 5 --rounds 8` |
| Fixed classes per client | `mpirun --hostfile src/distributed/hostfile -n 6 python3 src/distributed/fedavg_mpi.py --partition classes --classes-per-client 5 --clients 5` |
| Correctness gate | `python3 tests/test_correctness.py` |
| Split unit tests (no MPI, no data) | `python3 tests/test_partition.py` |
| Alpha sweep (the extension) | `python3 benchmarks/run_extension.py --mode mpi --rounds 60 --local-epochs 2 --alphas "0.05 0.1 0.3 1 10 1000"` |
| Sweep chart | `python3 benchmarks/plot_extension.py` |
| Worker benchmark | `bash benchmarks/run_benchmarks.sh` |
| Speedup chart | `python3 benchmarks/plot_speedup.py` |

Two different "IID" things live in this repo, and they are not the same file:
`--preset iid` is a Dirichlet draw at α = 1000 (almost IID, used as the
right-hand point of the sweep), while `--partition iid` is the explicit IID
split — every client gets an equal random slice holding all ten digits, which is
the sweep's baseline arm.

Every entry script accepts the same knobs: `--clients`, `--rounds`,
`--local-epochs`, `--participation`, `--partition {dirichlet,iid,classes}`,
`--alpha`, `--mu`, `--seed`, `--subset`, `--test-subset`, `--sample`, `--quiet`.

---

## Where every number comes from

| Number in this README | Produced by | Stored in |
|---|---|---|
| Accuracy, macro F1, rounds-to-90% for all seven sweep arms | `benchmarks/run_extension.py --mode serial` (the oracle; identical arithmetic to the MPI clients, see the correctness gate) | `benchmarks/extension_results.csv` |
| FedProx rows (μ = 0.01) | same sweep with `--mu 0.01` | same CSV, `mu` column |
| The sweep chart | `benchmarks/plot_extension.py` | `docs/extension_noniid.png` |
| 8.327e-17 weight difference, PASS | `tests/test_correctness.py` | `results/correctness_oracle.npz`, `results/correctness_mpi.npz` |
| 13.806 s / 70.842 s / 61.426 s timings, 0.9251 / 0.9214 / 0.9079 accuracy, 1.617 s / 5.316 s / 5.628 s data load | `TIME_TRAIN_SECONDS`, `TIME_LOAD_SECONDS`, `ACCURACY_FINAL`, `F1_MACRO_FINAL` on the current defaults (the serial, `--preset iid` and `--preset 5class` commands in the command table above) | reported in this README only — one laptop, not stored in the repo |
| Speedup vs workers | `benchmarks/run_benchmarks.sh` | `benchmarks/results.csv` — **not yet measured**, header only |

Two conventions worth knowing when reading the code's output:

- every run prints `ACCURACY_FINAL`, `F1_MACRO_FINAL` and `TIME_TRAIN_SECONDS`,
  and the two curves `ACC_CURVE` / `F1_CURVE` as comma-separated values;
- `TIME_TRAIN_SECONDS` covers the training loop only. Data loading, MPI startup
  and process teardown are excluded on purpose, because they are fixed costs
  that would otherwise be charged to the 1-worker case and inflate the speedup.

---

## Repository layout

```text
.
├── README.md                      this file
├── CONTRIBUTIONS.md               who owns which files, and Q&A preparation
├── docker-compose.yml             3-node cluster, one command
├── Dockerfile                     the single image all three nodes share
├── entrypoint.sh                  fixes results/ ownership before sshd starts
├── requirements.txt               the pinned python stack
├── Makefile                       optional shortcuts for every stage
├── .env.example                   the knobs, documented, with no secrets
├── .gitignore                     no datasets, no .env, no keys
├── src/
│   ├── common/
│   │   ├── fl_config.py           shapes, paths, the 50k/10k default scale
│   │   ├── fl_data.py             MNIST loader + the three splits
│   │   └── fl_common.py           model, schedule, seeding, presets (no MPI)
│   ├── models/
│   │   ├── preset_5class.py       the team's configuration: Dirichlet 0.5, 3 local epochs
│   │   ├── preset_iid.py          the near-IID reference: Dirichlet 1000
│   │   └── README.md              how a preset works
│   ├── serial/
│   │   ├── train_centralized.py   the plain one-process baseline
│   │   └── fedavg_oracle.py       the serial FedAvg oracle
│   └── distributed/
│       ├── fedavg_mpi.py          the MPI federated version
│       └── hostfile               2 slots on each of node0/node1/node2
├── data/
│   ├── README.md                  source, size, licence, checksums, the splits
│   ├── download.sh                fetches + verifies MNIST (never committed)
│   └── sample/                    a committed 500-row slice, runs offline
├── tests/
│   ├── test_correctness.py        oracle vs distributed -> PASS/FAIL
│   └── test_partition.py          the splits: coverage, determinism, skew
├── benchmarks/
│   ├── run_benchmarks.sh          1/2/4 workers x 3 runs -> results.csv
│   ├── results.csv                raw timings (header only until the sweep runs)
│   ├── plot_speedup.py            results.csv -> docs/speedup.png
│   ├── run_extension.py           the Dirichlet alpha sweep
│   ├── extension_results.csv      the measured sweep
│   └── plot_extension.py          extension_results.csv -> docs/extension_noniid.png
├── docs/
│   ├── architecture.png           the system diagram
│   ├── make_architecture.py       regenerates it
│   ├── extension_noniid.png       the extension chart
│   ├── speedup.png                the speedup chart (a labelled placeholder until the sweep runs)
│   ├── screenshots/               the capture list; files are added as they are taken
│   ├── FAILURE_LOG.md             three bugs, as debugging reports
│   └── slides.pdf                 the deck
├── results/                       run output (.npz), created at run time
└── CONTRIBUTIONS.md               see above
```

---

## Team and contributions

Six members, six parts. Each part is a complete slice of the system: its owner
can explain it, run it and answer questions about it without needing another
member's files. The full table, with the files each member owns and the
per-question Q&A preparation, is in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

| # | Member | GitHub | Part owned |
|---|---|---|---|
| 1 | Doaa Ahmed | `@DoaaAhmed91` | Cluster and build: the 3-node Docker cluster, the image, the entry points |
| 2 | Bassant Mostafa | `@bassant_demerdash` | Data pipeline and the three splits |
| 3 | Mohamed Ebrahim | `@ghonimoo` | Model, participation schedule, seeding, presets |
| 4 | Adham Abdelkader | `@Adhamabdelkader1` | Serial baseline, serial oracle, correctness gate, split tests |
| 5 | Sama Mohamed | `@samamohammed556` | The MPI federated version: server and client ranks, `Comm.Split`, aggregation |
| 6 | Zahraa Mohamed | `@Zahraa-028` | Benchmarks, the alpha extension and its chart, README, slides, failure log |

The git history is expected to match this table: a repository where one account
made every commit loses the individual-contribution marks.

---

## What we could not show, and why

Honest limits, kept in the README rather than in a footnote:

- **No measured speedup.** The worker sweep needs three machines; on one laptop
  the distributed run is slower (see [Timing](#timing-honestly)).
- **One seed.** The sweep is deterministic, so a rerun reproduces the numbers
  exactly, but a single seed cannot separate a 0.3-point difference from noise.
  The 8.9-point gap is far outside that.
- **A linear model.** These are softmax-regression clients, not CNNs, so the
  absolute accuracies sit below what MNIST allows and the shape of the curve
  could differ for a deeper model.
- **Client dropout is not handled.** A rank that dies mid-round still breaks the
  job. Only *scheduled* absence — not selected this round — is handled, by
  design, through `Comm.Split`.
- **CPU only.** No GPU path.

---

## Tech stack

| Piece | Version | Where it comes from |
|---|---|---|
| Python | 3.11 | `debian:bookworm-slim` |
| numpy | 1.24.2 | `python3-numpy` |
| mpi4py | 3.1.4 | `python3-mpi4py`, linked against the Open MPI below |
| Open MPI | 4.1.4 | `openmpi-bin` (provides `mpirun`) |
| matplotlib | 3.6.3 | `python3-matplotlib`, charts only |
| Docker | Compose v2 (`docker compose`) | the host |

The image prints these versions at the end of `docker compose build`, so the
build log is the evidence. `requirements.txt` pins the same versions for a
non-Docker (venv) run.

---

## Licence

No `LICENSE` file is committed yet, so the default applies: this is coursework,
all rights stay with its six authors, and reuse needs their permission. Before
publishing the repository as a reusable project, the team should commit a
licence — MIT is the usual choice for coursework like this, and it is a
one-file change.

The dataset is separate: **MNIST** is distributed by its authors (Yann LeCun,
Corinna Cortes, Christopher Burges) for research use, is fetched at run time by
`data/download.sh`, and is not covered by the repository's licence. See
[`data/README.md`](data/README.md) for the source, the checksums and the note on
redistribution.

---

## References

1. McMahan, Moore, Ramage, Hampson, Agüera y Arcas. *Communication-Efficient
   Learning of Deep Networks from Decentralized Data.* AISTATS 2017. (FedAvg)
2. Hsu, Qi, Brown. *Measuring the Effects of Non-Identical Data Distribution for
   Federated Visual Classification.* 2019, section 3. (the Dirichlet split)
3. Li, Sahu, Zaheer, Sanjabi, Talwalkar, Smith. *Federated Optimization in
   Heterogeneous Networks.* MLSys 2020. (FedProx)
4. LeCun, Cortes, Burges. *The MNIST database of handwritten digits.*
5. SCx61 Distributed Computing lab material, weeks 1–5: the Docker cluster, MPI
   point-to-point and collectives, `Comm.Split`, and the FedAvg round.
