# Beyond Grids: Multi-objective Bayesian Optimization With Adaptive Discretization

This repository contains the code for the Adaptive-ePAL algorithm, from the paper titled "Beyond Grids: Multi-objective Bayesian Optimization With Adaptive Discretization", published at TMLR.

## Abstract

We consider the problem of optimizing a vector-valued objective function $f$ sampled from a Gaussian Process (GP) whose index set is a well-behaved, compact metric space $(\mathcal{X},d)$ of designs. We assume that ${f}$ is not known beforehand and that evaluating ${f}$ at design $x$ results in a noisy observation of ${f}(x)$. Since identifying the Pareto optimal designs via exhaustive search is infeasible when the cardinality of $\mathcal{X}$ is large, we propose an algorithm, called Adaptive ${\epsilon}$-PAL, that exploits the smoothness of the GP-sampled function and the structure of $(\mathcal{X},d)$ to learn fast. In essence, Adaptive ${\epsilon}$-PAL employs a tree-based adaptive discretization technique to identify an ${\epsilon}$-accurate Pareto set of designs in as few evaluations as possible. We provide both information-type and metric dimension-type bounds on the sample complexity of ${\epsilon}$-accurate Pareto set identification. We also experimentally show that our algorithm outperforms other Pareto set identification methods.

## How to Install

To install the required dependencies, run the following command:

```bash
pip install -r requirements.txt
```

## Code Structure

- **`adaptive_epal_algo.py`**: This is the main file that contains the implementation of the Adaptive $\epsilon$-PAL algorithm, as described in the paper.
- **`algo_base.py`**: Defines the abstract base class `MultiObjMaxAlgo` for multi-objective maximization algorithms.
- **`run_configs.py`**: Contains dataclasses (`RunConfig` and `EpalConfig`) for storing the configuration parameters of the algorithm.
- **`util_classes/hypercube.py`**: Implements the `Hypercube` class, which represents a hypercube-shaped region in the design space.
- **`util_classes/reward.py`**: Contains the `Reward` class.
- **`util_classes/ucb_node.py`**: Implements the `UcbNode` class, which represents a node in the tree-based adaptive discretization structure of the design space.
