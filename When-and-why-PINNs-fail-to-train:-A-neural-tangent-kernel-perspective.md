# CS4240: Reproducibility project - When and why PINNs fail to train: A neural tangent kernel perspective

Group 94 
<p>Ali Ul Haq - 4621271</p>
<p>Ryan Moesman - 4233212</p>  
<p>Patrik Ahola - 5851769</p>

## Introduction
Physics-informed Neural Network (PINN) concerns the application of neural networks that are trained
to solve partial differential equations as a supervised learning task and respecting the law of physics
defined by the PDE and its conditions. Much application and research has been done with empirical
success, but not much research has been done to investigate of how these constrained neural networks
behave during training and why such models sometimes fail to train at all. The paper chosen for
the reproducibility project investigates the reason as to why Physics-informed neural networks have a
difficulty to train through the lens of Neural Tangent Kernel (NTK) theory. In this reproducibility plan
reference to this paper will be made as the authors of this paper. All information found is referenced
or otherwise attributed to the paper itself.

## Background Theory/Understanding

<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/234296670-148c0f39-8877-471a-a701-5faf95cbc138.png" width="1000" alt="PINN architecture"/>
  <br>
  <i><b>Figure 1:</b> PINN architecture<sup><a href="#ref1">[1]</a></sup></i>
</p>

A PINN, shown in Figure 1, learns to approximate the solution $u(x)$ by a (deep) Neural Network (NN)
$N(x, t, θ)$ with parameters $θ$, which is a collection of all parameters in the network, for a non-linear
Partial Differential Equation (PDE) with the following general form:

<p align="center"> $L[u](x, t) = f(x, t), ∀x ∈ Ω$ </p> 
<p align="center"> $u(x, t) = g(x, t), t ∈ [0, T], x ∈ ∂Ω$ </p> 

Where $L$ is a differential operator and $u(x)$ is the unknown solution with $x = (x_{1}, x_{2}, ..., x_{d})$ in bounded
domain $Ω$. For time-dependent problems, time $t$ is considered as an additional coordinate $x$ and $Ω$
denotes the spatio-temporal domain. The functions $f(x, t)$, $g(x, t)$ define the source/forcing function,
boundary condition of the PDE respectively.
The training of the network $N(x, t, θ)$, is a supervised learning process through an adaption of its
parameters $θ$ with respect to the the physical laws of the PDE. These physical laws are incorporated
as a composite loss function as shown by:

<p align="center"> $L(θ) = L_{r}(θ) + L_{b}(θ)$ </p>

Where $L_{r}$ denotes the loss of PDE residual and $L_{b}$ denotes the loss w.r.t. to the boundary
condition.

The Neural Tangent Kernel (NTK) Theory has been presented in the original work [2]. A
fully connected neural network was studied in the infinite-width limit, as a network function $F(x, θ)$, that maps an input vector $x$ to a
3 output vector $y = F(x, θ)$ with $θ$ being a parameter vector of the NN. During training it has
been shown that the dynamics or evolution of $F(x, θ)$ can be described as a kernel, which is random
at initialization and varies during training, but in the infinite-width limit it converges to an explicit
limiting kernel, the Neural Tangent Kernel, staying constant during training. 

The formulation of the NTK concerns the inner product of the network function gradient with respect
to the parameters $θ(t)$ at (training) time t.

<p align="center"> $K_{t}(x,x') = \left\langle \frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta}, \frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta} \right\rangle$ </p>

$L_{U}$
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

## Paper reprodruction
### Reproducibility goals
In our project, we strive to replicate the following outcomes from the target paper:
#### Primary
* Recreate <b>Figure 1</b> and <b>Figure 2</b> from the paper using PyTorch (original paper used TensorFlow)
    * Reproduce the subfigures from <b>Figure 1</b> of the paper
         * These subfigures display the eigenvalues of $K$, $K_{uu}$, and $K_{rr}$ at initialization ($n = 0$) for the 1D Poisson Equation $u(x) = sin(aπx)$ with different frequency component values of $a$ (1, 2, and 3) and a layer width of 100
    * Reproduce the subfigures from <b>Figure 2</b> of the paper
         * These subfigures illustrate the relative change of parameters $\theta$ and the NTK over 10,000 iterations for different layer widths (10, 100, 500) in subfigures (a) and (b), as well as the difference between the eigenvalues of the NTK at initialization and at the end (n=10,000)
#### Secondary
* Implement the Adaptive Training Algorithm from the paper and investigate its impact
* Investigate the performance of the Adam optimizer
* Experiment with a new PDE (Burgers' equation)

### Implementation
#### Setup
We began by importing the necessary packages, including PyTorch, which we utilized in creating the PINN. Additionally, we implemented the forcing and boundary functions for the 1D Poisson equation, as defined in the article,
```math
\begin{align}
\begin{split}
f(x) &= -a^{2} \pi \sin(a\pi x), \quad x \in [0,1] \\
g(x) &= 0, \quad x=0,1.
\end{split}
\end{align}
```
using the following Python code block: 
```python
# Forcing function
def f_x(a, x):
    fx = -(a**2)*(torch.pi**2)*torch.sin(a*torch.pi*x)
    return fx.view(-1,1)

# Boundary condition
def g_x(x, xb):
    ub = torch.zeros(x.size(), dtype=dtype)

    xb1_idx = torch.where(x == xb[0])[0]
    xb2_idx = torch.where(x == xb[1])[0]

    ub[xb1_idx] = 0
    ub[xb2_idx] = 0

    return ub.view(-1,1)
```
#### PINN
Our implementation of the PINN class includes one hidden (PyTorch) linear layer and utilizes Xavier weight initialization. The training process of our PINN can be outlined as follows:
1. Randomly generate $N$ samples of input $x$ of the boundary $x = 0,1$ and of the residual $x \in [0,1]$
```python
# Number of samples (N)
nr = 100
nb = 100

# Residual input samples (xr)
xr = torch.rand(nr, 1)

# Boundary input samples (xb)
xb = torch.cat((torch.zeros(nb//2, 1), torch.ones(nb//2, 1)), dim=0)
perm = torch.randperm(nb)
xb = xb[perm]
```
2. Pass the samples through the PINN $\mathcal{N}(x,\theta)$ to compute predicted solution $\hat{u}$
3. Use Pytorch Autograd to derive the necessary differential terms ( e.g. $u_{x} = \frac{\partial \hat{u}}{\partial x}, u_{xx} = \frac{\partial^{2}\hat{u}}{\partial^{2}x}$ ) with $\hat{u}$
```python
# Calculate second derivative of uhat: 'uhat_xx'
uhat_x = torch.autograd.grad(uhat, x, grad_outputs=torch.ones_like(uhat), create_graph=True)[0]
uhat_xx = torch.autograd.grad(uhat_x, x, grad_outputs=torch.ones_like(uhat_x), create_graph=True)[0]
```
4. Compute the loss using the composite loss function ( Equation $L(\theta)$ = $L_{r}(\theta)$ + $L_{b}(\theta)$ )
5. Calculate the gradient of the loss with respect to the parameters
6. Update the parameter $\theta$ using gradient descent.

#### NTK
We implemented the calculation of the Neural Tangent Kernel (NTK) using the following steps:
1. Compute the Jacobian of the network output $\hat{u}^{b}$ and $\hat{u}^{r}_{xx}$ w.r.t. the weights.
2. Compute the dot product of the Jacobians for each input pair of $x_{b}$ and $x_{r}$ to obtain $Kuu$, $Kur$ and $Krr$. 

In order to analyze the network's behaviour using the NTK matrices, we also had to compute each NTK submatrix's eigenvalues.

* Two seperate codes, to cross-refernce results
* 1 Person who verifies code and reads theory

## Results
<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/235143415-a9a6d3b4-db46-4532-9f14-16f0be76e916.png" width="1000" alt="Reproduction of Figure 1 of the paper"/>
  <br>
  <i><b>Figure 2:</b> Reproduction of Figure 1 of the paper<sup><a href="#ref1">[1]</a></sup></i>
</p>

The results in Figure 2 are consistent with Figure 1 the paper showing a large discrepancy between $K_{uu}$ and $K_{rr}$. The authors believe this to be one of the fundamental reasons for why PINNs often fail to train.

<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/235143933-920986ad-31ce-4511-950a-b7f44807f3e5.png" width="1000" alt="Reproduction of Figure 2 (a) and (b) of the paper"/>
  <br>
  <i><b>Figure 3:</b> Reproduction of Figure 2 (a) and (b) of the paper<sup><a href="#ref1">[1]</a></sup></i>
</p>

<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/235144050-2eaa3ea7-7c49-46f3-a721-b26a575f33a3.png" width="1000" alt="4K Mountains Wallpaper"/>
  <br>
  <i><b>Figure 4:</b> 4K Mountains Wallpaper<sup><a href="#ref1">[1]</a></sup></i>
</p>


The results from Figures 3 and 4 show that the relative changes in the parameters and the NTK clearly converges to zero as the width increases. Also, it is shown that the eigenvalues of the NTK at the start of the training get closer and closer to a constant Kernel as the width is increased. This supports the findings of the original paper and the NTK theory for the infinite-width limit stating that at this limit the NTK converges to a limiting kernel which is constant throughout the training.


* Show reproduced results
* Short dicussions of differences and findings
* Is it a implementation gap or a theory gap?

## Experimentation [Adam and Burgers' Equation]
### Adam optimization
An interesting question that arises is how a different optimization strategy affects the training dynamics of the PINN and its associated NTK. The study employed Stochastic Gradient Ddescent (SGD), yet optimization methods incorporating momentum and RMSprop, such as Adam, generally have a higher convergence rate and tend to lead to more optimal solutions [].  We implemented the Adam optimizer and compared its convergence rate with that of the vanilla SGD. The findings are illustrated in Figure ...



<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/235155081-26dc7100-6b8c-4f32-8116-0b869ef4c286.png" width="1000" alt="4K Mountains Wallpaper"/>
  <br>
  <i><b>Figure 4:</b> 4K Mountains Wallpaper<sup><a href="#ref1">[1]</a></sup></i>
</p>

<p align="center">
  <img src="https://user-images.githubusercontent.com/49863088/235155286-422cbb70-6603-4724-82eb-34451d8601c5.png" width="1000" alt="4K Mountains Wallpaper"/>
  <br>
  <i><b>Figure 4:</b> 4K Mountains Wallpaper<sup><a href="#ref1">[1]</a></sup></i>
</p>



### Burgers' equation

* Show results from experiments
* No need for large theoretical explanation it can all be a bit loose

## Conclusion
* Formal ending, can be very brief and short

