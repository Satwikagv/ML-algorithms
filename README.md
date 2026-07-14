# Machine Learning Algorithms From Scratch

A collection of classical machine learning algorithms implemented from first principles in NumPy — no `scikit-learn` model classes, no PyTorch/TensorFlow autograd. Each notebook pairs a from-scratch implementation with controlled experiments and written analysis, moving from basic model fitting to Bayesian inference and backpropagation.

This repository was built to develop a rigorous, math-first understanding of core ML methods: deriving the update rules, implementing them directly, and then empirically verifying the theory (bias-variance tradeoff, overfitting vs. model order, distance metrics, convergence behavior, etc.) rather than just calling a library function.

## Implemented Algorithms

- **Linear Regression** — closed-form least squares, polynomial basis expansion, Gaussian/sigmoidal basis functions, L2-regularized regression, stochastic gradient descent, and Bayesian (MAP) estimation with sequential posterior updates
- **Linear Classification** — least-squares classification, Linear Discriminant Analysis (LDA) and Fisher's Discriminant, the Perceptron algorithm, MAP/Bayes classification under Gaussian class-conditionals (shared and separate covariance), logistic regression via Iteratively Reweighted Least Squares (IRLS), and Gaussian Mixture Models fit with Expectation-Maximization
- **K-Nearest Neighbors** — a from-scratch KNN classifier with L1/L2 distance metrics, hold-out cross-validation for hyperparameter selection, and an application to MNIST digit classification
- **Neural Networks** — a 3-layer feedforward network (784→512→512→10) with ReLU activations and softmax output, trained on MNIST with a hand-derived and hand-implemented backpropagation pass

## Features

- All models (regression, classification, KNN, and the neural network) are implemented from scratch — the only external ML-adjacent library used is `scikit-learn`/`torchvision`, and only to *load* the MNIST and dataset utilities, never to train or predict.
- Every notebook opens with a short write-up of what's being tested and why, and closes with a written analysis of the observed results, not just plots.
- Experiments isolate one variable at a time (e.g. distance metric, model order, regularization strength, step size) so the effect of each design choice is visible on its own.
- Runnable directly in Google Colab via the badge at the top of each notebook.

## Repository Structure

| Notebook | Description |
|---|---|
| `Regression.ipynb` | Linear regression from error surfaces through Bayesian estimation: least-squares fitting, polynomial model order and overfitting, basis function comparison, SGD training, the bias-variance tradeoff, and sequential Bayesian (MAP) updates. |
| `Classification.ipynb` | Six classical classifiers compared on the same synthetic data: least-squares classification, LDA/Fisher discriminant analysis, the Perceptron, Bayes/MAP classification under Gaussian assumptions, logistic regression via IRLS, and GMM + EM. |
| `KNN.ipynb` | A from-scratch K-Nearest Neighbors classifier: hyperparameter selection via cross-validation, L1 vs. L2 distance, the effect of training set size and data distribution, and a final application to MNIST digit classification with a confusion matrix. |
| `Neural_networks.ipynb` | A 3-layer feedforward neural network built without any autodiff framework — manual forward pass, manual backpropagation, and mini-batch SGD training on MNIST. |

## Dataset

- **Synthetic 2D data** — Gaussian and Laplacian-distributed clusters generated with controlled means, covariances, and sample sizes, used throughout the regression, classification, and KNN notebooks to isolate the effect of individual modeling choices.
- **MNIST** — the standard handwritten digit dataset (28×28 grayscale images, 10 classes), used in `KNN.ipynb` (via `scikit-learn`'s `fetch_openml`) and `Neural_networks.ipynb` (via `torchvision.datasets`) purely as a data source, with all modeling done from scratch.

## Results

| Task | Result |
|---|---|
| KNN — synthetic Gaussian data | Best test accuracy **87.9%** at k=15, L2 distance (selected via hold-out cross-validation) |
| KNN — MNIST (5,000-sample subset) | **92–96%** test accuracy depending on k and distance metric |
| Feedforward NN — MNIST | **~93–95%** test accuracy after 30 epochs, trained fully from scratch (manual forward/backward pass) |
| Linear/Bayesian regression | Recovered true underlying parameters closely on noisy synthetic data; demonstrated overfitting past ~degree-9 polynomials on small samples, corrected by regularization and more data |
| Classification (6 methods) | All methods achieve **~90%+** accuracy on linearly-separable synthetic data; results diverge meaningfully on non-linearly-separable cases (e.g. Perceptron fails on XOR-like data, motivating the non-linear methods) |

## Learning Outcomes

- How bias and variance trade off against each other, and how that tradeoff is controlled by model complexity, regularization strength, and training set size.
- The mechanics of gradient-based optimization (SGD) versus closed-form solutions, and how learning rate and batch size affect convergence.
- How Bayesian inference over model parameters differs from point estimation, and how predictive uncertainty shrinks as more data is observed.
- The assumptions behind generative (LDA, Bayes/GMM) vs. discriminative (logistic regression, Perceptron) classifiers, and where each breaks down.
- How to derive and implement backpropagation manually, without relying on an autograd engine.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Pandas
- Jupyter Notebook
- scikit-learn (`fetch_openml`, used only for MNIST data loading)
- torchvision (`datasets.MNIST`, used only for MNIST data loading)
