# Deep Learning Optimizers — Complete Study Guide

A structured learning and research resource covering optimization algorithms used in Machine Learning and Deep Learning, from Gradient Descent to modern research optimizers.

**Level:** Beginner to Research  
**Focus:** Mathematical foundations, algorithmic differences, PyTorch implementation, controlled experimentation, and optimizer research.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Optimizer Classification](#2-optimizer-classification)
3. [Basic Gradient-Based Optimizers](#3-basic-gradient-based-optimizers)
4. [Momentum-Based Optimizers](#4-momentum-based-optimizers)
5. [Adaptive Learning-Rate Optimizers](#5-adaptive-learning-rate-optimizers)
6. [Adaptive and Momentum-Based Optimizers](#6-adaptive-and-momentum-based-optimizers)
7. [Advanced and Specialized Optimizers](#7-advanced-and-specialized-optimizers)
8. [Second-Order Optimizers](#8-second-order-optimizers)
9. [Modern Research Optimizers](#9-modern-research-optimizers)
10. [Derivative-Free Optimization](#10-derivative-free-optimization)
11. [Optimizer Comparison](#11-optimizer-comparison)
12. [Learning Roadmap](#12-learning-roadmap)
13. [Research Questions](#13-research-questions)
14. [Experimental Design](#14-experimental-design)
15. [Evaluation Metrics](#15-evaluation-metrics)

---

## 1. Introduction

An **optimizer** is an algorithm that updates the trainable parameters of a model—typically weights and biases—to minimize an objective or loss function.

A typical neural-network training cycle consists of:

1. **Forward propagation:** Compute predictions.
2. **Loss calculation:** Measure the difference between predictions and targets.
3. **Backpropagation:** Calculate gradients of the loss with respect to model parameters.
4. **Optimization:** Use the gradients and the optimizer's update rule to modify parameters.

A basic gradient-based update is:

\[
\theta_{t+1}=\theta_t-\eta g_t
\]

where:

- \(\theta_t\): model parameters at step \(t\)
- \(\eta\): learning rate
- \(g_t=\nabla_\theta L(\theta_t)\): gradient of the loss

Different optimizers transform or combine gradient information in different ways. Consequently, the same gradient can produce different parameter updates under different optimizers.

There is no fixed, universally agreed total number of optimizers. New algorithms and variants continue to be proposed.

## 2. Optimizer Classification

The following categories are a practical learning-oriented classification. Some algorithms combine ideas from multiple categories.

| Category | Representative optimizers |
|---|---|
| Basic gradient-based methods | Batch GD, SGD, Mini-batch SGD |
| Momentum-based methods | Momentum, Nesterov Accelerated Gradient (NAG) |
| Adaptive learning-rate methods | AdaGrad, RMSProp, AdaDelta |
| Adaptive methods with momentum | Adam, AdamW, Nadam, AMSGrad |
| Advanced and specialized methods | RAdam, AdamP, LARS, LAMB |
| Second-order and quasi-Newton methods | Newton's Method, BFGS, L-BFGS |
| Modern research optimizers | Lion, Adafactor, Sophia, Muon |
| Derivative-free methods | Genetic Algorithm, PSO, CMA-ES, Differential Evolution |

---

## 3. Basic Gradient-Based Optimizers

These methods establish the foundation for understanding modern optimization algorithms.

### 3.1 Batch Gradient Descent

Batch Gradient Descent calculates the gradient using the entire training dataset before performing a parameter update.

\[
\theta_{t+1}=\theta_t-\eta\nabla L(\theta_t)
\]

**Characteristics**
- Uses all training samples for each update.
- Provides a gradient based on the full training objective.
- Can require substantial memory and computation for large datasets.
- Performs one parameter update per full-dataset pass.

### 3.2 Stochastic Gradient Descent (SGD)

SGD updates parameters using the gradient from one randomly selected training sample.

\[
\theta_{t+1}=\theta_t-\eta\nabla L_i(\theta_t)
\]

**Characteristics**
- Performs frequent parameter updates.
- Has a noisier gradient estimate than full-batch training.
- Can be computationally efficient per update.
- May exhibit fluctuations near a minimum.

### 3.3 Mini-batch Gradient Descent

Mini-batch Gradient Descent calculates the average gradient over a subset of the training data.

\[
\theta_{t+1}=\theta_t-\eta\frac{1}{B}\sum_{i=1}^{B}\nabla L_i(\theta_t)
\]

where \(B\) is the batch size.

**Characteristics**
- Balances gradient stability and update frequency.
- Enables efficient GPU parallelism.
- Is the standard training approach in many deep-learning workflows.

---

## 4. Momentum-Based Optimizers

Momentum methods incorporate information from previous gradients or updates.

### 4.1 Momentum

One common momentum formulation is:

\[
v_t=\beta v_{t-1}+g_t
\]

\[
\theta_{t+1}=\theta_t-\eta v_t
\]

where \(\beta\) controls the contribution of the previous velocity.

**Potential benefits**
- Can accelerate movement in directions with consistent gradients.
- Can reduce oscillations in some directions.
- Uses information from previous optimization steps.

### 4.2 Nesterov Accelerated Gradient (NAG)

NAG evaluates the gradient at a look-ahead position. One common formulation is:

\[
v_t=\beta v_{t-1}+\nabla L(\theta_t-\eta\beta v_{t-1})
\]

\[
\theta_{t+1}=\theta_t-\eta v_t
\]

**Key idea:** Estimate the gradient at the anticipated position rather than only at the current parameters.

---

## 5. Adaptive Learning-Rate Optimizers

Adaptive methods adjust the effective step size using statistics of past gradients. In many such methods, different parameters receive different effective learning rates.

### 5.1 AdaGrad

AdaGrad accumulates squared gradients:

\[
G_t=G_{t-1}+g_t^2
\]

\[
\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
\]

**Potential benefits**
- Parameter-wise adaptive scaling.
- Can be useful for sparse features and infrequent updates.

**Limitation**
- The accumulated squared gradients never decrease, so effective learning rates can become very small.

### 5.2 RMSProp

RMSProp uses an exponential moving average of squared gradients:

\[
v_t=\rho v_{t-1}+(1-\rho)g_t^2
\]

\[
\theta_{t+1}=\theta_t-\frac{\eta}{\sqrt{v_t}+\epsilon}g_t
\]

**Key idea:** Replace AdaGrad's unbounded accumulation with a moving average.

### 5.3 AdaDelta

AdaDelta tracks moving averages of squared gradients and squared parameter updates. A common formulation is:

\[
E[g^2]_t=\rho E[g^2]_{t-1}+(1-\rho)g_t^2
\]

\[
\Delta\theta_t=-\frac{\operatorname{RMS}[\Delta\theta]_{t-1}}{\operatorname{RMS}[g]_t}g_t
\]

\[
E[\Delta\theta^2]_t=\rho E[\Delta\theta^2]_{t-1}+(1-\rho)(\Delta\theta_t)^2
\]

where \(\operatorname{RMS}[x]=\sqrt{E[x^2]+\epsilon}\).

**Key idea:** Use the scale of previous updates to determine the scale of current updates.

---

## 6. Adaptive and Momentum-Based Optimizers

### 6.1 Adam (Adaptive Moment Estimation)

Adam combines an exponentially weighted average of gradients with an exponentially weighted average of squared gradients.

**First moment:**

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

**Second moment:**

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

**Bias correction:**

\[
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

**Parameter update:**

\[
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\]

**Key characteristics**
- Uses first- and second-moment estimates.
- Applies bias correction.
- Provides parameter-wise adaptive scaling.
- Is widely used across deep-learning applications.

### 6.2 AdamW

AdamW separates weight decay from Adam's adaptive gradient update. A simplified decoupled update is:

\[
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}-\eta\lambda\theta_t
\]

where \(\lambda\) is the weight-decay coefficient.

**Key idea:** Decoupled weight decay is not identical to simply adding an L2 penalty to the loss when using adaptive optimization.

### 6.3 Nadam

Nadam combines Adam-style adaptive moment estimation with a Nesterov-style momentum formulation.

**Key idea:** Adaptive moment estimation plus a look-ahead momentum concept.

### 6.4 AMSGrad

AMSGrad modifies Adam's second-moment handling by maintaining a running maximum:

\[
v_t^{\max}=\max(v_{t-1}^{\max},v_t)
\]

Its update uses the maximum second-moment estimate, with the relevant bias-corrected formulation depending on the implementation.

**Key idea:** Address certain convergence issues identified in Adam.

---

## 7. Advanced and Specialized Optimizers

| Optimizer | Main concept | Example use case |
|---|---|---|
| RAdam | Rectified Adam variance | Adaptive optimization |
| AdamP | Projection-based parameter updates | Certain scale-sensitive models |
| LARS | Layer-wise adaptive rate scaling | Large-batch training |
| LAMB | Layer-wise adaptive moments | Large-batch deep learning |

These methods are designed to address specific optimization challenges. Their effectiveness depends on the model, data, hyperparameters, and training setup.

---

## 8. Second-Order Optimizers

First-order methods use gradient information. Second-order methods use curvature information, commonly represented by the Hessian.

### 8.1 Newton's Method

\[
\theta_{t+1}=\theta_t-H^{-1}\nabla L(\theta_t)
\]

where:

\[
H=\nabla^2 L(\theta)
\]

The Hessian contains second-order partial derivatives of the loss.

### 8.2 BFGS

BFGS is a quasi-Newton method that builds an approximation to the inverse Hessian using gradient and parameter differences.

### 8.3 L-BFGS

L-BFGS is a limited-memory version of BFGS. It stores a small history of parameter and gradient changes instead of maintaining a full Hessian approximation.

**Considerations**
- Curvature information can improve optimization on suitable problems.
- Hessian-related computation can be expensive for large neural networks.
- These methods are often more practical for smaller models or specific optimization settings.

---

## 9. Modern Research Optimizers

| Optimizer | Main idea |
|---|---|
| Lion | Sign-based updates with momentum |
| Adafactor | Memory-efficient adaptive second-moment estimation |
| Sophia | Uses an approximate curvature-related estimate |
| Muon | Matrix-oriented updates using an orthogonalization procedure |

These algorithms are active areas of optimization research, particularly in large-model training. They should be evaluated empirically rather than assumed to outperform established optimizers in every setting.

---

## 10. Derivative-Free Optimization

Derivative-free methods do not require gradients of the objective function. They can be useful when gradients are unavailable, unreliable, or expensive to obtain.

| Method | Main principle |
|---|---|
| Genetic Algorithm (GA) | Evolutionary selection and mutation |
| Particle Swarm Optimization (PSO) | Collective search inspired by swarm behavior |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy |
| Differential Evolution (DE) | Population-based mutation and recombination |

**Potential applications**
- Black-box optimization.
- Hyperparameter search.
- Engineering design.
- Problems with non-differentiable objectives.

These methods are generally distinct from the backpropagation-based optimizers used for routine neural-network training.

---

## 11. Optimizer Comparison

| Optimizer | Momentum / history | Adaptive gradient scaling | Requires gradients |
|---|---|---|---|
| Batch GD | No | No | Yes |
| SGD | No | No | Yes |
| Momentum SGD | Yes | No | Yes |
| NAG | Yes | No | Yes |
| AdaGrad | Accumulated squared gradients | Yes | Yes |
| RMSProp | Moving average of squared gradients | Yes | Yes |
| AdaDelta | Moving averages of gradients and updates | Yes | Yes |
| Adam | First and second moments | Yes | Yes |
| AdamW | First and second moments | Yes | Yes |
| Nadam | Adam moments + Nesterov-style momentum | Yes | Yes |
| AMSGrad | Adam moments + maximum second moment | Yes | Yes |
| Lion | Momentum-like sign updates | No Adam-style scaling | Yes |
| Newton | Curvature information | Curvature-based | Yes |
| Genetic Algorithm | Population history | No | No |
| PSO | Particle velocity and personal/global best | No | No |

*This table is a high-level comparison; implementation details and algorithm variants can differ.*

---

## 12. Learning Roadmap

### Phase 1 — Foundation
- [ ] Batch Gradient Descent
- [ ] Stochastic Gradient Descent
- [ ] Mini-batch Gradient Descent

### Phase 2 — Momentum
- [ ] Momentum
- [ ] Nesterov Accelerated Gradient

### Phase 3 — Adaptive Learning Rate
- [ ] AdaGrad
- [ ] RMSProp
- [ ] AdaDelta

### Phase 4 — Adaptive Methods with Momentum
- [ ] Adam
- [ ] AdamW
- [ ] Nadam
- [ ] AMSGrad

### Phase 5 — Advanced and Modern Optimizers
- [ ] RAdam
- [ ] AdamP
- [ ] LARS
- [ ] LAMB
- [ ] Lion
- [ ] Adafactor
- [ ] Sophia
- [ ] Muon

### Phase 6 — Second-Order Optimization
- [ ] Newton's Method
- [ ] BFGS
- [ ] L-BFGS

### Phase 7 — Research and Experimentation
- [ ] Controlled optimizer comparison
- [ ] Learning-rate sensitivity analysis
- [ ] Batch-size sensitivity analysis
- [ ] Convergence and stability analysis
- [ ] Generalization analysis
- [ ] Statistical significance testing
- [ ] Optimizer modification and ablation studies

---

## 13. Research Questions

The following questions are intended to guide mathematical study and controlled experiments. They are research questions, not established conclusions.

### A. Gradient and Parameter-Update Mechanisms

**RQ1 — Differences in Update Dynamics:**  
When SGD, Momentum, RMSProp, and Adam receive the same current gradient at a given parameter point, how do their update equations produce different update directions and magnitudes, and how do these differences affect their subsequent optimization trajectories?

**RQ2 — Influence of Gradient History:**  
How does the use of historical gradient information affect update direction, update magnitude, convergence behavior, and training stability across different optimizer families?

**RQ3 — Gradient Noise and Variance:**  
How do gradient variance and stochastic noise influence convergence speed, optimization stability, and generalization performance across optimizers under different batch sizes?

### B. Learning Rate and Adaptive Optimization

**RQ4 — Fixed Learning Rate in Adaptive Optimizers:**  
How does using a fixed global base learning rate affect the convergence, stability, and final performance of adaptive optimizers such as AdaGrad, RMSProp, and Adam, given that these methods also apply parameter-wise gradient scaling?

**RQ5 — Learning-Rate Sensitivity:**  
How does optimizer sensitivity to the base learning rate vary across model architectures, dataset characteristics, batch sizes, and training stages?

**RQ6 — Parameter-Wise Adaptation:**  
To what extent does parameter-wise adaptive scaling improve optimization when model parameters have substantially different gradient magnitudes, frequencies of updates, or statistical properties?

**RQ7 — Evolution of Effective Learning Rates:**  
How do effective parameter-wise learning rates evolve during training in adaptive optimizers, and how are these changes associated with convergence speed, stability, and generalization?

### C. Convergence and Optimization Stability

**RQ8 — Convergence Efficiency:**  
Under controlled and computationally fair experimental conditions, how do different optimizers compare in terms of convergence rate, number of updates, wall-clock training time, and computational resource consumption?

**RQ9 — Sources of Training Instability:**  
How do momentum coefficients, adaptive gradient scaling, epsilon values, and weight decay individually and jointly affect gradient behavior and training stability?

**RQ10 — Optimization in Non-Convex Loss Landscapes:**  
How do different optimizer families behave around saddle points, high-curvature regions, flat regions, and local minima in non-convex neural-network loss landscapes?

**RQ11 — Reproducibility Across Random Seeds:**  
How much variation in convergence, final performance, and training stability is introduced by random initialization and data-order randomness for each optimizer?

### D. Generalization and Model Robustness

**RQ12 — Training Loss versus Generalization:**  
Why can two optimizers achieve similar training losses but different validation and test performances, and which optimization characteristics are associated with this difference?

**RQ13 — Generalization Gap:**  
How does optimizer selection affect the generalization gap between training and validation performance across different model capacities and dataset sizes?

**RQ14 — Geometry of Minima:**  
Do different optimizers converge to minima with measurably different local geometric properties, such as sharpness or flatness, and how strongly are these properties associated with generalization?

**RQ15 — Robustness Under Distribution Shift:**  
How does optimizer selection influence model performance under input noise, data corruption, and distribution shifts that are not represented in the training distribution?

### E. Mathematical and Algorithmic Improvements

**RQ16 — Adam versus AdamW:**  
Under matched experimental settings, how does decoupled weight decay in AdamW differ from L2 regularization used with Adam in terms of parameter shrinkage, convergence, validation performance, and generalization?

**RQ17 — Interaction Between Momentum and Adaptive Scaling:**  
Under what conditions does combining momentum-based updates with adaptive gradient scaling improve convergence efficiency, and when might this combination negatively affect generalization or stability?

**RQ18 — Improving Moment Estimation:**  
Can alternative gradient normalization or moment-estimation strategies reduce sensitivity to hyperparameters and improve stability without introducing unacceptable computational overhead?

**RQ19 — Memory and Computational Efficiency:**  
How can optimizer state, memory usage, and computational complexity be reduced while preserving competitive convergence and generalization performance?

**RQ20 — Layer-Wise Optimization:**  
Can assigning different learning rates or optimizer configurations to different network layers improve training efficiency or generalization compared with a single optimizer configuration applied uniformly across the model?

---

## 14. Experimental Design

A reliable optimizer comparison requires a controlled experimental protocol.

### 14.1 Controlled Variables

Keep the following consistent when comparing optimizers:

- Dataset and preprocessing pipeline.
- Model architecture and parameter initialization policy.
- Training, validation, and test splits.
- Batch size and number of training epochs or update steps.
- Data augmentation and regularization.
- Hardware and software environment, where practical.
- Evaluation procedure.

### 14.2 Independent Variables

Vary selected factors systematically:

- Optimizer type.
- Base learning rate.
- Weight decay.
- Momentum coefficients.
- Batch size.
- Random seed.
- Learning-rate schedule.
- Layer-wise learning-rate configuration.

Avoid changing many factors simultaneously unless using a planned factorial or hyperparameter-search design.

### 14.3 Repeated Experiments

- Use multiple independent random seeds.
- Report mean and standard deviation.
- Keep the test set separate from model and hyperparameter selection.
- Record failed or unstable runs.
- Compare both update-based and wall-clock performance.

### 14.4 Ablation Studies

For a proposed optimizer modification, isolate the contribution of each component.

For example:

1. Baseline optimizer.
2. Baseline + modified momentum.
3. Baseline + modified gradient scaling.
4. Baseline + both modifications.
5. Full proposed optimizer.

This helps determine which component contributes to any observed improvement.

---

## 15. Evaluation Metrics

| Metric | Purpose |
|---|---|
| Training Loss | Measures optimization of the training objective |
| Validation Loss | Measures performance on held-out validation data |
| Test Accuracy | Measures classification performance |
| Macro F1-score | Measures class-balanced classification performance |
| Convergence Steps | Measures updates required to reach a defined target |
| Wall-clock Time | Measures actual training duration |
| Peak GPU Memory | Measures memory requirements |
| Gradient Norm | Tracks gradient magnitude |
| Update Norm | Tracks parameter-update magnitude |
| Generalization Gap | Compares training and validation performance |
| Mean and Standard Deviation | Measures performance and variability across runs |

For statistical comparison, use appropriate tests and confidence intervals. Select the statistical method based on the experimental design and distributional assumptions.

---

## Conclusion

Understanding optimizers requires more than knowing their names or applying them through a framework. It requires understanding their mathematical update rules, assumptions, computational costs, and behavior under controlled experimental conditions.

The central research objective is not simply to identify a universally best optimizer. It is to understand:

- Why an optimizer behaves in a particular way.
- Under which conditions it performs well or poorly.
- How its hyperparameters affect optimization.
- How optimization behavior relates to generalization and robustness.
- Whether a principled modification can improve its performance.

**Learn the mathematics. Implement the algorithms. Design controlled experiments. Analyze the evidence.**
