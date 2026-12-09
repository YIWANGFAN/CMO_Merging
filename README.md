# CMO merging

**Research question.** Given LoRA adapters trained on different image classification tasks, which combination of adapters works well across the tasks, and can solutions found for earlier task sets help initialize the search when a new task arrives?

**Start reading** with `run_timestep()`. It follows one task set from adapter features to candidate weights, measured task accuracies, and the initializer used at the next timestep. **Start running** with the two-task CIFAR experiment below. [One timestep in Python](cmo_merging/experiment.py) · [Experiment entry point](run_experiment.py)

## Follow one timestep

Consider the first step of CL-8, where the tasks are CIFAR-10 and CIFAR-100. A candidate is a pair of coefficients. For example, `(0.3, 0.8)` means applying 0.3 times the CIFAR-10 adapter update and 0.8 times the CIFAR-100 update to the shared CLIP backbone. Each task keeps its own classifier. Measuring the merged backbone therefore gives a pair of accuracies, and improving one can come at a cost to the other.

| Question | What to look for in the code |
| --- | --- |
| **Where do the first candidates come from?** | `feature_matrix()` computes 12 features per adapter, including coordinates in the **current task set’s** PCA basis. `DeepSetsFusion` combines each adapter’s encoding with the mean set encoding. Its 15 heads produce 15 joint candidates. For this example, the feature matrix is `(2, 12)` and the candidate matrix saved to disk is `(15, 2)`. [Features](cmo_merging/features.py) · [DeepSets](cmo_merging/model.py) |
| **What does one fitness evaluation measure?** | `merge_with_weights()` applies the weighted LoRA deltas. `evaluate_merge()` runs the resulting vision encoder and the corresponding classifier on each task. The search receives one measured accuracy per task for each evaluated candidate. [Fusion and evaluation](cmo_merging/evaluation.py) |
| **How is the evaluation budget spent?** | Read `optimize_with_prescreen()`, then `ExactFitnessProblem.prescreen()`. MOEA/D selects parents for different reference directions. The RBF Gaussian process estimates each task’s accuracy and uncertainty for the offspring. Prescreening selects candidates to evaluate with CLIP. Only measured candidates enter the archive used for parent selection and the final front. [Search loop](cmo_merging/prescreen_moead.py) · [GP](cmo_merging/surrogate.py) |
| **What carries over when MNIST arrives?** | `train_initializer()` fits a **fresh** DeepSets model on weight vectors from accumulated task sets. Hungarian matching aligns the unordered target solutions with the output heads, and a diversity term encourages distinct predictions. The next step loads this checkpoint, recomputes features for all three adapters, and predicts 15 three-dimensional candidates. [Training](cmo_merging/train.py) · [Matching and diversity loss](cmo_merging/model.py) |

For a layer with base weight $W_0$, the search varies one coefficient $w_i$ per adapter, shared across its layers:

$$
W(w) = W_0 + \sum_{i=1}^{n} w_i\,\frac{\alpha_i}{r_i} B_i A_i, \qquad w_i \in [0,1].
$$

The coefficients vary independently. For two or three tasks, each raw accuracy is an objective. For more tasks, the three maximization objectives are the overall mean, the mean of the weakest $k$ tasks, and the mean of the strongest $k$ tasks, with $k=\max(1,\lfloor n/4\rfloor)$. The strict Pareto set contains measured solutions that are non-dominated under these objectives. When it has fewer than 15 members, additional measured solutions from successive non-dominated layers can supply training labels. The results record both the strict front size and the size of this final selection. [Objective definition](cmo_merging/search.py) · [Front selection](cmo_merging/prescreen_moead.py)

## Run a first experiment

Run the commands from this directory with Python 3.10+ on Linux. For GPU experiments, install compatible PyTorch and torchvision builds for your CUDA environment. Install the project dependencies with:

```bash
python -m pip install -e '.[benchmarks]'
```

The two-task experiment uses the following inputs. The same layout extends to the other tasks.

```text
adapters/
  cifar10_r16/best_adapter/    # adapter_config.json, adapter_model.safetensors, classifier.pt
  cifar100_r16/best_adapter/   # same three files
  base_model/model.safetensors
data/                         # dataset directories, e.g. CIFAR10/ and CIFAR100/
weights/pareto_centralized_model_new.pt
```

- **Task adapters and heads.** Supply adapters for the same backbone with matching target layers and a common LoRA scale. Plain directories such as `adapters/cifar10/` also work. Each `classifier.pt` contains a linear classifier for the pooled vision hidden state, as a state dictionary or under its `state_dict` key.
- **Two base-model inputs.** `--base-model` is the backbone on which accuracy is measured (default Hub ID `openai/clip-vit-base-patch32`, or a local Transformers directory). `--base-model-dir` supplies reference weights for the normalized-norm **feature**. Use the feature reference used to train your initializer. The extractor maps attention names to ViT-style keys; unmatched keys contribute zero. [Feature computation](cmo_merging/direction_features.py)
- **Initializer and images.** Supply a 12-feature, mean-aggregation, 15-head checkpoint to reproduce a trained start. Omitting `--initial-checkpoint` initializes DeepSets randomly. `--image-root` defaults to `data/`. The loaders download supported datasets. For Cars and FER2013, prepare `cars/test/<class>/` and `FER2013/test/<class>/`. For DTD, provide `DTD/dtd/images/` and `DTD/dtd/labels/test1.txt`. [Task names, splits and transforms](cmo_merging/datasets.py)

**First run.** This is one timestep on two tasks, with a reduced budget of 15 initial measurements and one further measurement after GP prescreening. One training epoch is enough to inspect how the next initializer is produced. Full experiments use the settings in the next section.

```bash
python run_experiment.py continual --timesteps cifar10,cifar100 \
    --initial-checkpoint weights/pareto_centralized_model_new.pt \
    --adapters-dir adapters --base-model-dir adapters/base_model --image-root data \
    --population 16 --initial-exact 15 --exact-per-gen 1 --generations 2 --epochs 1 \
    --ea-seed 1 --run-dir runs/first_pair
```

Open `runs/first_pair/t00_cifar10_cifar100/`. In `moead_results.json`, `datasets` gives the order for both `best_weights` and `best_raw_accuracy`. Compare this selected vector to `initial_solutions.npy`; then open `final_pareto_front.json` to see the other measured weight–accuracy trade-offs used as labels. `surrogate_report.json` counts true evaluations and GP predictions separately. `centralized.pt` is the initializer available for the next task set.

```python
import json
from pathlib import Path

step = Path("runs/first_pair/t00_cifar10_cifar100")
result = json.loads((step / "moead_results.json").read_text())
for task, weight, accuracy in zip(result["datasets"], result["best_weights"], result["best_raw_accuracy"]):
    print(f"{task:10s}  coefficient={weight:.3f}  accuracy={accuracy:.2%}")
```

To exercise the same method before obtaining benchmark assets, the bundled CPU example builds a tiny CLIP model, two adapters and two images, evaluates candidates, retrains, and checks resume. Its scores are solely for checking execution.

```bash
OMP_NUM_THREADS=2 python tests/test_workflow.py -v
```

## Reproduce the continual and dynamic protocols

CL-8 and CL-16 have **different task orders**. Each starts with two tasks and adds one task per timestep.

| Protocol | Timesteps | Task order |
| --- | ---: | --- |
| CL-8 | 7 | cifar10 → cifar100 → mnist → emnist → stl10 → flowers102 → eurosat → dtd |
| CL-16 | 15 | cifar10 → cars → emnist → eurosat → cifar100 → fashionmnist → fer2013 → flowers102 → food101 → gtsrb → mnist → oxfordiiitpet → pcam → renderedsst2 → resisc45 → stl10 |

**Continual experiments.** These commands show how to reproduce two individual trajectories under the common-initializer protocol. The CL-16 example reads the seven fronts from the preceding CL-8 seed-1 run. The same initial checkpoint is supplied to both. [Task schedules](cmo_merging/schedules.py)

```bash
python run_experiment.py continual --preset cl8 --ea-seed 1 \
    --initial-checkpoint weights/pareto_centralized_model_new.pt --run-dir runs/cl8_seed1

python run_experiment.py continual --preset cl16 --ea-seed 2 \
    --initial-checkpoint weights/pareto_centralized_model_new.pt \
    --prior-fronts runs/cl8_seed1 --run-dir runs/cl16_seed2
```

**Dynamic experiment.** Each timestep samples a task set from the pool. `--env-seed` controls which tasks appear; `--ea-seed` controls LHS sampling, crossover and mutation within each set.

```bash
python run_experiment.py dynamic --num-timesteps 10 --min-k 2 --max-k 8 \
    --env-seed 2025 --ea-seed 2 --initial-checkpoint weights/pareto_centralized_model_new.pt \
    --run-dir runs/dynamic_seed2
```

**Pretraining from existing fronts.** A researcher who already has measured solutions can fit the initializer separately. The input directory contains one `final_pareto_front.json` per task-set subdirectory.

```bash
python train_initializer.py --fronts runs/cl8_seed1 --output weights/trained_initializer.pt
```

**Search and training budget.** The default initial pool contains 15 DeepSets candidates and 40 Latin hypercube samples. The search initially measures 25 candidates and budgets five new measurements per subsequent generation. Five generations give a budget of 45 measurements for up to eight tasks; ten generations give 70 for larger sets. One measurement evaluates one weight vector on all current tasks. Retraining defaults to 15 epochs of Adam at a learning rate of `1e-4`, using 15 sampled solutions per eligible environment. A repeated run command resumes from the last completed timestep.

## Multi-seed comparison and reporting

To study sensitivity to evolutionary search, keep each task order, the initial DeepSets checkpoint, the evaluation budget and the training settings fixed. Vary the EA seed over 1–5. The Python driver runs five full trajectories per protocol. All five CL-16 runs receive the seven fronts from the same CL-8 seed-1 trajectory. [Multi-seed experiment in Python](run_multiseed.py)

```bash
python run_multiseed.py --initial-checkpoint weights/pareto_centralized_model_new.pt \
    --runs-root runs/multiseed

# Rebuild the table from completed timesteps at any point.
python cmo_merging/summarize.py runs/multiseed
```

The **historical CL-16 seed 1** had first-step predictions consistent with the *final CL-8 initializer*. The public five-seed protocol starts every trajectory from the supplied common checkpoint. To study the historical condition, pass the last CL-8 `centralized.pt` and the corresponding CL-8 fronts explicitly, and identify that initialization when reporting the result.

For each timestep, the selected solution maximizes mean raw accuracy within the final selection. Its mean normalized accuracy is $100\,n^{-1}\sum_i a_i/r_i^{\mathrm{ref}}$, where $a_i$ is its measured accuracy on task $i$ and $r_i^{\mathrm{ref}}$ is that task's reference accuracy. Both metrics describe performance on the evaluation splits used during search. Flowers102 and Oxford-IIIT Pet draw holdouts on each evaluation; EuroSAT and RESISC45 use fixed splits. [Reference accuracies](cmo_merging/prescreen_moead.py) · [Evaluation splits](cmo_merging/datasets.py)

In `runs/multiseed/results.csv`, both accuracy columns are percentages. For the final CL-8 comparison, select `experiment=cl8, timestep=6`; for CL-16, select `experiment=cl16, timestep=14`. Each filter yields one observation per completed seed. Report the mean and sample standard deviation across those five observations. To plot the trajectory, apply the same aggregation at each timestep.
