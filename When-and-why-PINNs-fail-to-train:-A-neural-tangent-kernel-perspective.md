# When and why PINNs fail to train: A neural tangent kernel perspective

This wiki concerns the report of the reproducibility project of the paper for the course CS4240: Deep Learning.
By:
* Patrik Ahola - 5851769
* Ali Ul Haq - 4621271
* Ryan Moesman - 4233212

The chosen paper for this project is: *When and why PINNs fail to train: A neural tangent kernel perspective* by authors[Sifan Wang, Xinling Yu, Paris Perdikaris]:  https://arxiv.org/abs/2007.14527 . Whereby figure 1 and figure 2 are the main results that need to reproduced. The implementation of the result presented in this report have been done using the Pytorch framework.


## Introduction
Physics-informed Neural Network (PINN) concerns the application of neural networks that are trained
to solve partial differential equations as a supervised learning task and respecting the law of physics
defined by the PDE and its conditions [1]. Much application and research has been done with empirical
success, but not much research has been done to investigate of how these constrained neural networks
behave during training and why such models sometimes fail to train at all. The paper  investigates the reason as to why Physics informed neural network have a difficulty to train through the lens of Neural Tangent Kernel (NTK) theory. 
This report presents the implementation and results produced for the toy problem, *Poisson 1D* equation from the NTK perspective, but also observe how training behaves using a different optimizer, Adam. Moreover, to provide insight on whether the NTK theory is applicable on other PDE problems. The Viscous Burger 1D PDE is also analysed.


## Background Theory/Understanding

![Figure 1: PINN architecture](https://user-images.githubusercontent.com/49863088/234296670-148c0f39-8877-471a-a701-5faf95cbc138.png)
<p align="center">
 <i> Figure 1: PINN architecture </i>
</p>  

A PINN, shown in Figure 1, learns to approximate the solution $u(x)$ by a (deep) Neural Network (NN)
$N(x, t, θ)$ with parameters $θ$, which is a collection of all parameters in the network, for a non-linear
Partial Differential Equation (PDE) with the following general form:

<p align="center"> $L[u](x, t) = f(x, t), ∀x ∈ Ω$ </p> 
<p align="center"> $u(x, t) = g(x, t), t ∈ [0, T], x ∈ ∂Ω$ </p> 

Where $L$ is a differential operator and $u(x)$ is the unknown solution with $x = (x1, x2, ..., xd)$ in bounded
domain $Ω$. For time-dependent problems, time $t$ is considered as an additional coordinate $x$ and $Ω$
denotes the spatio-temporal domain. The functions $f(x, t)$, $g(x, t)$ define the source/forcing function,
boundary condition of the PDE respectively.
The training of the network $N(x, t, θ)$, is a supervised learning process through an adaption of its
parameters $θ$ with respect to the the physical laws of the PDE. These physical laws are incorporated
as a composite loss function as shown by:

<p align="center"> $L(θ) = L_{r}(θ) + L_{b}(θ)$ </p>

Where $L_{r}$ denotes the loss of PDE residual and $L_{b}$ denotes the loss w.r.t. to the boundary
condition.

The Neural Tangent Kernel (NTK) Theory has been presented in the original work [2], whereby a
fully conected neural network was studied in the infinite-width limit, where the neurons of a network’s
hidden layer(s) are infinitely wide, as a network function $F(x, θ)$, that maps an input vector $x$ to an
3 output vector $y = F(x, θ)$ with $θ$ being a parameter vector of the NN. At initialization a NN will
converge to a Gaussian Process in the infinite-width limit. During training it has
been shown that the dynamics or evolution of $F(x, θ)$ can be described as a kernel, which is random
at initialization and varies during training, but in the infinite-width limit it converges to an explicit
limiting kernel, the Neural Tangent Kernel, staying constant during training. This made it possible
to study the training of a NN through a function space instead of the parameters space. Whereby for
NTK one could gain insight and observe the training of a NN to the positive-definiteness of the NTK
and for the latter one would study convergence of the training through a complex non-convex cost
function.

The formulation of the NTK concerns the inner product of the network function gradient with respect
to the parameters $θ(t)$ at (training) time $t$.

<p align="center"> $K_{t}(x,x') = \left\langle \frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta}, \frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta} \right\rangle$ </p>

Following the expression of the NTK and the general form of PINN, the authors of the paper have applied NTK theory to PINN. Defining the data points 

```math
\{x_{b}^{i}, g(x_{b}^{i})\}_{i=1}^{N_{b}}
```
and 

```math 
L[u](t) = L[u](x_{r}, \theta(t)) = \{L[u](x_{r}^{i},\theta(t))\}_{i=1}^{N_{r}} 
```

It can then be defined on how the solution $u(t)$ and
$L\[u](t)$ evolve during training by gradient descent, which is expressed as:

```math
\begin{bmatrix}
\frac{du(x_{b},\theta(t))}{dt} \\
\frac{dL[u](x_{b},\theta(t))}{dt}
\end{bmatrix} = -

\underbrace{
\begin{bmatrix}
    \mathbf{K_{uu}(t)} & \mathbf{K_{ur}(t)} \\
    \mathbf{K_{ru}(t)} & \mathbf{K_{rr}(t)} 
\end{bmatrix}}_{\mathbf{K(t)}}

\begin{bmatrix}
    \hat{u}(\mathbf{x_{b}, \theta(t)})    - g(\mathbf{x_{b}}) \\
    L[\hat{u}](\mathbf{x_{r}, \theta(t)}) - f(\mathbf{x_{r}})
\end{bmatrix}
```

As is evident from the NTK matrix $K(t)$ above, there are multiple sub matrices (sub kernels),
$Kuu$, $Kur$, $Krr$ in the NTK, for which each kernel can be related to convergence of the respective
losses. The full matrix, K can is used as an indicator of the overall loss. Each (i, j)-th entry of the
matrices can expressed as following:

```math
\begin{align}
\begin{split}
  (K_{uu})_{ij}(t) &= 
  \left\langle \frac{d\hat{u}(x_{b}^{i}, \theta(t) )}{d\theta}, \frac{d\hat{u}(x_{b}^{j}, \theta(t) )}{d\theta} \right\rangle \\
  (K_{ur})_{ij}(t) &= 
  \left\langle \frac{d\hat{u}(x_{b}^{i}, \theta(t) )}{d\theta}, \frac{dL[\hat{u}](x_{r}^{j}, \theta(t) )}{d\theta} \right\rangle \\
  (K_{rr})_{ij}(t) &= 
  \left\langle \frac{dL[\hat{u}](x_{r}^{i}, \theta(t) )}{d\theta}, \frac{dL[\hat{u}](x_{r}^{j}, \theta(t) )}{d\theta} \right\rangle 
\end{split}
\end{align}
```
                                                 
* PINN + NTK theory, very short and brief. Just put main equations and figures and that's it

## Reproducibility goals
Our main goal for this project was to implement the Physics Informed Neural Network (PINN), test it using the Poisson equation and analyze the PINN's characteristics by implementing and using the NTK. 

### Replication goals
* Need to reproduce fig 1 and fig 2 of the paper
* What do these results mean


The reproducibility project of the paper concerns to reproduce the results given in the Figure 1 and 2
of the paper.
In Figure 1 of the paper the eigenvalues of and $K$, $K_{uu}$ and $K_{rr}$ are plotted over the indices at initialization ($n = 0$)
for the 1D Poisson Equation $u(x) = sin(aπx)$. A $width = 100$ is used.
The NTK formulation was defined earlier. As $K$ is defined as the inner product of the network
function gradient with respect to the parameters $θ$, the submatrices $K_{uu}$ and $K_{rr}$ are defined as the
inner products of the predicted solution gradient (for $K_{uu}$) and the PDE-loss gradient (for $K_{rr}$) w.r.t
$θ$.

The eigenvalues thus provide great insight into the NTK’s and its submatrices sensitivity w.r.t the
change in the parameters. A low eigenvalue for $K$ indicates a low change or response in the network
to changing parameters. From the figures, can be seen that the eigenvalues for $K_{uu}$ are much
smaller than the eigenvalues for $K_{rr}$. This shows a discrepancy between the two which the authors
suspect to be one of the fundamental reasons for PINNs to often fail.

In Figure 2 of the paper, for verifying the convergence the authors use a network with one hidden layer. The batch sizes, $N_r$ and $N_b$ are set to 100. The network approximates the solution for the "toy problem" with frequency amplitude $a = 1$. Thus the solution used is $u(x) = \sin(\pi x)$. This network is trained over 10 000 iterations with a small learning rate of $10^{-5}$ using layer widths of $10$, $100$ and $500$. The results are then plotted in three different windows. Window (a) shows the relative change of parameters, (b) 
the relative change of the NTK over the iterations for the three different layer widths. Window (c) shows the eigenvalue of the NTK for the width 500 at initialization $(n = 0)$ and at the end of training $(n = 10 000)$.  

Based on the results from Figure 2, the relative changes in the parameters and the NTK clearly converges
to zero as the width increases. Also, the eigenvalue of the NTK stays almost exactly the
same through the iterations, which is consistent with the NTK theory stating that at the
infinite-width limit, the NTK converges to a limiting kernel which is constant throughout the training.

### Experimentation

* Result from using Adam optimizer and little explanation of difference

### Implementation

* Two seperate codes, to cross-refernce results
* 1 Person who verifies code and reads theory

## Results

* Show reproduced results
* Short dicussions of differences and findings
* Is it a implementation gap or a theory gap?

## Experimentation [ADAM and Burger's Equation]

* Show results from experiments
* No need for large theoretical explanation it can all be a bit loose

## Conclusion
* Formal ending, can be very brief and short

# References
* [1] Maziar Raissi, Paris Perdikaris, and George E Karniadakis. “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations”. In: Journal of Computational Physics 378 (2019), pp. 686–707.
* [2] Sifan Wang, Xinling Yu, and Paris Perdikaris. When and why PINNs fail to train: A neural tangent kernel perspective. 2020. doi:10.48550/ARXIV.2007.14527. url: https://arxiv.org/abs/2007.14527
* [3] Eugene Golikov, Eduard Pokonechnyy, and Vladimir Korviakov. Neural Tangent Kernel: A Survey. 2022. arXiv: 2208.13614 [cs.LG].
* [4] Arthur Jacot, Franck Gabriel, and Clément Hongler. “Neural Tangent Kernel: Convergence and Generalization in Neural Networks”. In: CoRR abs/1806.07572 (2018). arXiv: 1806.07572. url: http://arxiv.org/abs/1806.07572.


