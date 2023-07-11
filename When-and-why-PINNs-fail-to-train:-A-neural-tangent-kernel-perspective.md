
This wiki concerns the report of the reproducibility project of the paper for the course CS4240: Deep Learning.
By:
* Patrik Ahola - 5851769
* Ali Ul Haq - 4621271
* Ryan Moesman - 4233212

The chosen paper for this project is: *When and why PINNs fail to train: A neural tangent kernel perspective* by authors [Sifan Wang, Xinling Yu, Paris Perdikaris]:  https://arxiv.org/abs/2007.14527 . Whereby figure 1 and figure 2 are the main results that need to reproduced. The implementation of the result presented in this report have been done using the Pytorch framework.

Responsibilities:

* Ali Ul Haq: Create Implementation 1, created outline blog. Checked theoretical correctness of the blog. Implemented the PINN, Poisson 1D problem and Viscous Burger 1D. 
* Ryan Moesman: Create Implementation 2, Cross-validate results with implementation 1 and helped with creating implementation 1. Created replication goals and general overview of the code methodhology. Implemented the NTK computation, create initial outline of the PINN code.
* Patrik Ahola: Primarily responsible for the blog, filled in background theory, put in results and the theoretical info. Checked on whether implementation 1 and 2 ran correctly on hardware. 


# 1 Introduction
Physics-informed Neural Network (PINN) concerns the application of neural networks that are trained to solve partial differential equations as a supervised learning task and respecting the law of physics defined by the PDE and its conditions. Much application and research has been done with empirical success, but not much research has been done to investigate of how these constrained neural networks behave during training and why such models sometimes fail to train at all.

The paper chosen for the reproducibility project investigates the reason as to why Physics informed neural network have a  difficulty to train through the lens of Neural Tangent Kernel (NTK) theory. In this reproducibility plan reference to this paper will be made as the authors of this paper. All information found is referenced or otherwise attributed to the paper itself.

This report presents the implementation and results produced for the toy problem, *Poisson 1D* equation from the NTK perspective, but also observe how training behaves using a different optimizer, Adam. 

# 2. Background Theory 

## 2.1 PINN
<p align="center">
  <img src="https://pub.mdpi-res.com/applsci/applsci-10-05917/article_deploy/html/images/applsci-10-05917-g002.png" width="500" alt="Reproduction of Figure 1 of the paper"/>
  <br>
  <i>Figure 1: PINN architecture schematic [1]</i>
</p>

The schematic shown in Figure 1 is an example of a PINN network that learns to approximate the solution $u(x, t)$ by a (deep) Neural network (NN) $\mathcal{N}(\mathbf{x,t};\mathbf{\theta})$ with parameters $\mathbf{\theta}$, which is a collection of all parameters in the network (weights & biases), for a (non-linear) Partial Differential Equation (PDE), for example, the following form[2,3]:

```math
\begin{split}
L [u] (x,t) &= f(x,t), \hspace{1cm} \forall x \in \Omega \\
u(x,t)    &= g(x,t), \hspace{1.3cm} t \in [0,T], \hspace{1cm} x\in \partial\Omega
\end{split}
```

Where $L$ is the differential operator and $u(x,t)$ is the unknown solution with $x=(x_{1}, x_{2}, ... x_{d})$ in bounded domain $\Omega$. For non-stationary problems, time $t$ is considered as an additional coordinate of $x$,  with thus $\Omega$ being the spatio-temporal domain. 
The functions $f(x,t), g(x,t)$ define the source/forcing function and boundary condition of the PDE respectively. 

The training of  $\mathcal{N}(\mathbf{x,t};\mathbf{\theta})$, is a supervised learning process through an adaption of its parameters $\theta$ with respect to the physical laws of the PDE. These physical laws are incorporated as a composite loss function as shown by the equation below:

```math
\mathcal{L}(\theta) = \mathcal{L}_{r}(\theta) + \mathcal{L}_{b}(\theta)
```

Where $\mathcal{L_{r}}$ denotes the loss of PDE residual, $\mathcal{L_{b}}$ denotes the loss of w.r.t. to the boundary condition. These losses are formulated as following:

```math
\begin{split}
r(\mathbf{x, \theta})   &= L[\hat{u}](x, t, \theta) - f(x, t) \\
\mathcal{L}_{r}(\theta) &= \frac{1}{2}\sum_{i=1}^{N_{r}} |r(x_{r}^{i}, t, \theta)|^{2} \\
\mathcal{L}_{b}(\theta) &= \frac{1}{2}\sum_{i=1}^{N_{b}} |\hat{u}(x_{b}^{i}, t, \theta) - g(x_{b}^{i}, t)|^2
\end{split}
```

Here $\hat{u}(x)$ is the prediction by the PINN and $N_{r}$, $N_{b}$  denote the batch sizes for the training data, which can be randomly sampled at each iteration of a gradient descent algorithm, such as:

```math 
\theta_{n+1} = \theta_{n} - \eta \nabla_{\theta} \mathcal{L}(\theta_{n}) 
```

Here, $\theta_{n}$ are the parameters at step $n$ and are adjusted based on the gradient of the loss function with $\eta$ being the learning step that determines the magnitude at which the weights will be adjusted. 

## 2.2 NTK
The Neural Tangent Kernel (NTK) Theory has been presented in the original work[^3] whereby a fully connected neural network was studied in the infinite-width limit. Whereby a neural network that is random initialized will be equivalent to a Gaussian Process in the infinite-width limit, thus connecting them to kernel methods. The figure below illustrates such a behavior.

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235188957-245e55b0-28c3-4df6-a212-ab7f23ce6b3f.gif" width="500"/>
  <br>
  <i>Figure 2: Infinite-width limit NN</i>
</p>

The original work of the NTK theory proved that the evolution of a neural network can be described by a kernel, the neural tangent kernel (NTK). As the neural network is random initialized, this NTK will also be random. As the network goes to the infinite-width, this NTK stays *constant* during training. In general the computation of the NTK concerns the inner product of the network function gradient with respect to the parameters $\theta(t)$ at (training) time $t$.

```math 
K_{t}(x,x') = \left\langle
\frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta}, \frac{\partial \mathcal{F}(x,\theta(t))}{\partial \theta} \right\rangle 
```

Here $x$ and $x'$ are two different input vectors. This kernel convergences to a deterministic kernel $\Theta^{L}(x,x')$ at random initialization as the width of hidden layer(s) (L) goes to infinity.

The NTK can intuitively be found through the gradient descent dynamics by taking a infinitesimally small learning rate and substituting a simple loss function, one can write the evolution of the parameters over time yielding the following expression. This gradient descent dynamics equation can be seen as a gradient flow ordinary differential equation (ODE). 
For a network $\mathcal{N}(x;\theta)$

1.  Taking the derivative w.r.t. time $t$ the evolution of the network $\mathcal{N}$ can be determined using the chain rule

```math
\dot{\mathcal{F}}(x,\theta_t) = \nabla_{\theta} \mathcal{F}(x,\theta(t)) \dot\theta_t
```

2. As per the gradient descent, take infinitesimally learning rate and rewrite to find gradient descent dynamics, w.r.t. data pair $(x, x')$: 

```math
\begin{split}
\underset{\eta \rightarrow 0}{lim} \frac{\theta_{n+1} - \theta_{n}}{\eta} &= -\nabla_{\theta}\mathcal{L}(\theta)\\
\dot \theta_{t}   &=  -\nabla_{\theta} (\frac{1}{2} | \mathbf{\mathcal{F}(x,\theta_{t})} - \mathbf{\overline{y}}|^{2})\\
&=-\nabla_{\theta} \mathbf{\mathcal{F}(x',\theta)} (\mathbf{\mathcal{F}(x',\theta)} - \mathbf{\overline{y}})
\end{split}
```


3. Express the evolution of model predictions over time with:

```math
\dot{\mathcal{F}}(x,\theta_t) =  -\underbrace{\nabla_{\theta} \mathbf{\mathcal{F}(x,\theta)} \nabla_{\theta} \mathbf{\mathcal{F}(x',\theta)}}_{\text{Neural Tangent Kernel}}
        (\mathbf{\mathcal{F}(x',\theta)} - \mathbf{\overline{y}})
```

This results in the NTK expression :

```math
\mathbf{K(x,x')} = \nabla_{\theta} \mathbf{\mathcal{F}(x,\theta)} \nabla_{\theta} \mathbf{\mathcal{F}(x',\theta)}
```

## 2.3 PINN + NTK 

Following the expression of the NTK in the previous section and the general form of PINN in section, the authors of the reproducibility paper have applied NTK theory to PINN. The definition how the solution $u(t)$ and $L [u] (t)$ evolve during training by gradient descent, is expressed as: 

```math 
\begin{bmatrix}
\frac{du(x_{b},\theta(t))}{dt} \\
\frac{dL [u] (x_{b},\theta(t))}{dt}
\end{bmatrix} = - \underbrace{
\begin{bmatrix}
    \mathbf{K_{uu}(t)} & \mathbf{K_{ur}(t)} \\
    \mathbf{K_{ru}(t)} & \mathbf{K_{rr}(t)} 
\end{bmatrix}}_{\mathbf{K(t)}}
\begin{bmatrix}
    \hat{u}(\mathbf{x_{b}, \theta(t)})    - g(\mathbf{x_{b}}) \\
    L[\hat{u}](\mathbf{x_{r}, \theta(t)}) - f(\mathbf{x_{r}})
\end{bmatrix}
```

As is evident from the NTK matrix $\mathbf{K(t)}$ above, there are multiple sub matrices (*sub kernels*), $\mathbf{K_{uu}, K_{ur}, K_{rr}}$ in the NTK, for which each kernel can be related to convergence of the respective losses. The full matrix, $\mathbf{K}$ can is used as an indicator of the overall loss. Each $(i,j)$-th entry of the matrices can expressed as following:

```math
\begin{split}
  (K_{uu})_{ij}(t) &= 
  \left\langle \frac{d\hat{u}(x_{b}^{i}, \theta(t) )}{d\theta}, \frac{d\hat{u}(x_{b}^{j}, \theta(t) )}{d\theta} \right\rangle \\
  (K_{ur})_{ij}(t) &= 
  \left\langle \frac{d\hat{u}(x_{b}^{i}, \theta(t) )}{d\theta}, \frac{dL[\hat{u}](x_{r}^{j}, \theta(t) )}{d\theta} \right\rangle \\
  (K_{rr})_{ij}(t) &= 
  \left\langle \frac{dL[\hat{u}](x_{r}^{i}, \theta(t) )}{d\theta}, \frac{dL[\hat{u}](x_{r}^{j}, \theta(t) )}{d\theta} \right\rangle 
\end{split}
```

One can also simplify the expression of this matrix as Jacobian matrices of $u(t)$ and $L$ with respect to $\theta$, resulting in the following expressions:

```math
\begin{align}
\begin{split}
    \mathbf{J_{u}}  &= \frac{d\hat{u}(x_{b}, \theta(t) )}{d\theta}, \hspace{2cm} \mathbf{J_{r}}  = \frac{dL[\hat{u}](x_{r}, \theta(t) )}{d\theta}  \\ 
    \mathbf{K_{uu}} &= \mathbf{J}_{u}(t)\mathbf{J}_{u'}^{T}(t), \hspace{2cm} \mathbf{K_{rr}} = \mathbf{J}_{r}(t)\mathbf{J}_{r'}^{T}(t) \\ 
\end{split}
\end{align}
```

Resulting in the NTK described as:

```math
    \mathbf{K(t)}   = 
    \begin{bmatrix}
        \mathbf{J}_{u}(t) \\
        \mathbf{J}_{r}(t)
    \end{bmatrix}
    \begin{bmatrix}
        \mathbf{J}_{u}^{T}(t) & \mathbf{J}_{r}^{T}(t)
    \end{bmatrix}
```

The authors utilized the NTK to investigate on whether PINNs are spectrally biased. The term "spectral bias" concerns the characteristic of a neural network to learn a low frequency function of a problem primarily and not a high frequency frequency and its components. Low frequency function is a function that vary globally, but without local fluctuations. This investigation was done by using the property of the NTK not changing during training, leading to an expression where the NTK matrix can be decomposes w.r.t. to its eigenvalues through, which the decrease of absolute training error can be characterized. 
One particular finding is that the components of the target function corresponding to kernel eigenvalues with larger values will be learned faster. As the eigenvalues of the NTK of PINNs decay rapidly, the convergence with respect to high-frequency components of the target function will be slowed down considerably. 

This results in the finding that one can define the eigenvalues of the NTK through the expression of Equation \ref{eq:NTK_short_form} and by using the positive-definiteness property of the NTK:

```math
    \begin{split}
        \sum_{i=1}^{N_{b} + N_{r}} \lambda_{i}(t) &= Tr(\mathbf{K(t)}) = Tr(\mathbf{J}_{u}^{T}(t)\mathbf{J}_{u}(t) + \mathbf{J}_{r}^{T}(t)\mathbf{J}_{r}(t)) \\ 
        &= Tr(\mathbf{J}_{u}^{T}(t)\mathbf{J}_{u}(t))  + Tr(\mathbf{J}_{r}^{T}(t)\mathbf{J}_{r}(t)) \\ 
        &= \sum_{i=1}^{N_{b}} \lambda_{i}^{uu}(t) + \sum_{i=1}^{N_{r}} \lambda_{i}^{rr}(t)
    \end{split}
```

Where $\lambda_{i}(t), \lambda_{i}^{uu}(t), \lambda_{i}^{rr}(t)$ denote the eigenvalues of $\mathbf{K}(t)$, $\mathbf{K_{uu}}(t)$, $\mathbf{K_{rr}}(t)$. 

# 3. Poisson 1D Problem 

The authors applied the Physics informed neural network (PINN) to a 1D poisson PDE equation, with the solution $u(x) = \sin(a\pi x)$ where $a$ denotes different frequency amplitudes. This problem is used as a *toy problem* to investigate the training of a PINN through a NTK theory lens. 

```math
\begin{align}
    u_{xx} &= f(x), \hspace{1cm} \forall x \in \Omega\\
    u(x)   &= g(x), \hspace{1cm} x \in \partial \Omega \\
\end{align}
```

Whereby $f(x)$ concerns a source term and $g(x)$ a boundary condition, with the following definitions: 

```math
\begin{align}
    f(x) &= -a^{2}\pi^{2}\sin(a\pi x), \hspace{0.5cm} x \in [0,1] \\
    g(x) &= 0, \hspace{0.5cm} x = 0,1
\end{align}
```

The use of different frequency amplitudes allows the investigation of the spectral bias of the PINN network and using different widths one can study the behavior of the NTK converging.
Through using the model problem of this PDE problems the authors have found that the convergence rate of the $K_{rr}$ is much greater than $K_{uu}$ with the consequence that the PDE residual converges much faster than fitting the PDE boundary conditions, which may prevent that the network approximating the correct solutions. 
This discrepancy in convergence rate is one of the fundamental reasons as to why PINNs can often fail to train and yield accurate predictions and the authors have provided a practical technique to address this.

The convergence rate for a kernel matrix $K \in \mathcal{R}^{n \times n}$ is defined as the mean of all eigenvalues $\lambda_{i}$ :

```math
c = \frac{\sum_{i=1}^{n}{\lambda_{i}}}{n} = \frac{Tr(K)}{n}
```

Where the higher c denotes higher convergence rate. 

## 3.1 Adaptive training
One of the main reasons why PINN's tend to fail, according to the authors, is due to a significant discrepancy in convergence rate. When some components converge with a different rate than others this may lead to either under or over fitting which will ultimately result in a poor model. One way to track the convergence rate of different components of the network is by analyzing the NTK matrix and in particular its eigenvalues. A higher value of the NTK's eigenvalues relate to a higher rate of change in the network's weights and is therefore equal to a higher convergence rate. While lower eigenvalues, on the other hand, close to zero, indicate that the network's weights don't change a lot anymore and that the network has more or less converged. 
The authors utilized this information and proposed a novel training strategy which involves modifying the NTK eigenvalues to remove the discrepancy in convergence and improve the accuracy of the model during training. To do this they added two tunable hyper-parameters, $\lambda_{b}$ and $\lambda_{r}$, to the loss function, giving:

```math
\begin{equation}
\mathcal{L}(\theta) = \lambda_{b}\mathcal{L}_{b}(\theta)+\lambda_{r}\mathcal{L}_{r}(\theta)
\end{equation}
```

Which corresponds to the following dynamics of outputs $u(x, \theta(t))$ and $\mathcal{L}u(x, \theta(t))$:

```math
\begin{aligned}
\begin{bmatrix}\frac{du(x_{b},\theta(t))}{dt} \\
\frac{d\mathcal{L}[u](x_{r},\theta(t))}{dt}
\end{bmatrix}
& = -
\begin{bmatrix}
    \mathbf{\lambda_{b}K_{uu}(t)} & \mathbf{\lambda_{r}K_{ur}(t)} \\
    \mathbf{\lambda_{b}K_{ru}(t)} & \mathbf{\lambda_{r}K_{rr}(t)} 
\end{bmatrix}\cdot
\begin{bmatrix}
    \hat{u}(\mathbf{x_{b}, \theta(t)})    - g(\mathbf{x_{b}}) \\
    \mathcal{L}[\hat{u}](\mathbf{x_{r}, \theta(t)}) - f(\mathbf{x_{r}})
\end{bmatrix}\\
& =
\tilde{\mathbf{K}}(t)\cdot
\begin{bmatrix}
    \hat{u}(\mathbf{x_{b}, \theta(t)})    - g(\mathbf{x_{b}}) \\
    \mathcal{L}[\hat{u}](\mathbf{x_{r}, \theta(t)}) - f(\mathbf{x_{r}})
\end{bmatrix}
\end{aligned}
```

Here we can observe that changing the values of hyperparameters $\lambda_{b}$ and $\lambda_{r}$ also directly changes the eigenvalues of the NTK matrix $\tilde{\mathbf{K}}(t)$. So by introducing these two hyperparameters and tuning them, the rate of convergence can be controlled for each loss term individually. In order to prevent under or overfitting, they are tuned in such a way that both the residual loss term as well as the boundary loss term both converge at an equal rate. Tuning of these hyperparameters is an adaptive process which takes place repeatedly after a set amount of iterations, $n = 1,...,S$ , and each can be calculated as followed:

```math
\lambda_{b} = \frac{\sum^{N_{b} + N_{r}}_{i=1} \lambda_{i}(n)}{\sum_{i=1}^{N_{b}} \lambda_{i}^{uu}(n)}
```

```math
\lambda_{r} = \frac{\sum_{i=1}^{N_{r}+N_{b}}\lambda_{i}(n)}{\sum_{i=1}^{N_{r}}\lambda_{i}^{rr}}
```

The calculated hyperparameter values are then thus used to calculate the modified total loss function. And the calculated loss is then, in its turn, used to calculate the new the parameter values, $\theta_{n+1}$, using stochastic gradient descent:

```math
\theta_{n+1} = \theta_{n} - \eta \nabla_{\theta} \mathcal{L}(\theta_{n}) 
```

# 4. Paper reproduction Methodology
## 4.1 Reproducibility goals
In our project, we strive to replicate the following outcomes from the target paper:
### 4.1.1 Primary
* Recreate <b>Figure 1</b> and <b>Figure 2</b> from the paper using PyTorch (original paper used TensorFlow)
    * Reproduce the subfigures from <b>Figure 1</b> of the paper
         * These subfigures display the eigenvalues of $K$, $K_{uu}$, and $K_{rr}$ at initialization ($n = 0$) for the 1D Poisson Equation $u(x) = sin(aπx)$ with different frequency component values of $a$ (1, 2, and 3) and a layer width of 100
    * Reproduce the subfigures from <b>Figure 2</b> of the paper
         * These subfigures illustrate the relative change of parameters $\theta$ and the NTK over 10,000 iterations for different layer widths (10, 100, 500) in subfigures (a) and (b), as well as the difference between the eigenvalues of the NTK at initialization and at the end for a width layer of 500
### 4.1.2 Secondary
* Investigate the performance of the Adam optimizer
* Implement the Adaptive Training Algorithm from the paper and investigate its impact

## 4.2 Implementation

### 4.2.1 PDE Setup
We began by importing the necessary packages, including PyTorch, which we utilized in creating the PINN. Additionally, we implemented the forcing and boundary functions for the 1D Poisson equation, as defined in the paper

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
def f_x(a, x):
    """
    Source/Forcing function
    """
    fx = -(a**2)*(torch.pi**2)*torch.sin(a*torch.pi*x)
       
    return fx

def g_x(x, xb):
    """
    Boundary condition
    """
    
    ub = torch.zeros(x.size(), dtype=dtype)

    xb1_idx = torch.where(x == xb[0])[0]
    xb2_idx = torch.where(x == xb[1])[0]

    ub[xb1_idx] = 0
    ub[xb2_idx] = 0

    return ub
```

The PDE and its residuals were created using sympy, which allows for easy formulation.

### 4.2.2 PINN
Our implementation of the PINN class includes one hidden (PyTorch) linear layer and utilizes Xavier weight initialization. The training process of our PINN can be outlined as follows:
1. Generate $N$ samples of input $x$ of the boundary $x = 0,1$ and of the residual $x \in [0,1]$
```python
# Define PDE domain
X_0,X_N = 0.,1.
X_bc  = [X_0, X_N]

# Number of points
NX  = 100
dx = (X_N - X_0) / NX

# Create points for interior and boundary
Xr = torch.linspace(X_0, X_N, NX, dtype=dtype, device=device, requires_grad=True).view(-1,1)
Xb = torch.randint(0, 2, (NX,1),  dtype=dtype, device=device, requires_grad=True)
X  = torch.hstack((Xr, Xb))

# Batch size
Br      = 100 
Bb      = 100
rand_sampler = RandomSampler(X, replacement=True)
XTrain       = DataLoader(X, Br ,sampler=rand_sampler)
```

2. Pass the samples through the PINN $\mathcal{N}(x,\theta)$ to compute predicted solution $\hat{u}$
```python

xr = x[:,0].view(-1,1).to(device); xb = x[:,1].view(-1,1).to(device)
x = torch.stack([xr, xb], dim=0)

### Predict interior points
u_hat_x   = net(xr)
# determine gradients w.r.t interior points
U_x       =  net.compute_pde_gradient(u_hat_x, xr)
### BOUNDARY DOMAIN
u_hat_xb    = net(xb)
# determine gradients w.r.t boundary points
U_xb       =  net.compute_pde_gradient(u_hat_xb, xb)
# Compute forcing/source function
fx = f_x(a, xr).T.to(device)
# compute boundary condition
gx = g_x(xb, X_bc).T.to(device)

# Stack
U = torch.stack((U_x, U_xb), dim=0)

## Backward step
net.backward(x, U, fx, gx)
epoch_loss += net.loss.item()
if i == len(XTrain) - 1:
    x_prime  = x
```

3. Use Pytorch Autograd to derive the necessary differential terms ( e.g. $u_{x} = \frac{\partial \hat{u}}{\partial x}, u_{xx} = \frac{\partial^{2}\hat{u}}{\partial^{2}x}$ ) with $\hat{u}$
```python
ux   = torch.autograd.grad(u,  x, grad_outputs=torch.ones_like(u),   create_graph=True)[0]
uxx  = torch.autograd.grad(ux, x, grad_outputs=torch.ones_like(ux),  create_graph=True)[0]
```
4. Compute the loss using the composite loss function ( Equation $L(\theta)$ = $L_{r}(\theta)$ + $L_{b}(\theta)$ )
5. Calculate the gradient of the loss with respect to the parameters
6. Update the parameter $\theta$ using gradient descent.

### 4.2.3 NTK
The computation of the NTK was done in the jacobian manner, where for each sample of the respective solution at boundary $\hat{u}(x_{b}$ and linear operator $L [\hat{u}] (x_{r} $, the jacobian w.r.t. the parameters $\theta$ was determined. Using the computation of the resp. sub-matrices the whole matrix can then be computed. This is done using the following python function 

```python
def compute_vjp(lhs, params, v):
    row = torch.autograd.grad(lhs, params, grad_outputs=v, retain_graph=True)
    return row

def compute_jacobian(self, x1, x2, grad_fn, residual_fn, compute_grad=True, offload=True):

    device = self.device
    dtype  = self.dtype

    #### forward pass points with current parameters and compute gradients w.r.t points

    # Compute for batch set 1
    y1      = self.forward(x1)
    y1_grad = grad_fn(y1, x1)

    # Compute for batch set 2
    y2   = self.forward(x2)
    y2_grad = grad_fn(y2, x2)

    #### Compute LHS of PDE equation and set the rhs to zero
    rhs = torch.zeros((x1.shape[0],1), dtype=dtype, device=device).T

    # batch set 1
    lhs1 = residual_fn(x1.T, y1_grad, rhs).view(-1)

    # batch set 2
    lhs2 = residual_fn(x2.T, y2_grad, rhs).view(-1)

    # Dimension should be the same for batch set 1 and 2
    N   = lhs1.shape[0]
    I_N = torch.eye(N, dtype=dtype, device=device)

    jacobian = torch.vmap(self.compute_vjp, (None, None, 0), chunk_size=400)

    #### Compute the Jacobian
    if N <= 400:
        J_y1 = list(torch.autograd.grad(lhs1, self.parameters(), I_N, is_grads_batched=True))
        J_y2 = list(torch.autograd.grad(lhs2, self.parameters(), I_N, is_grads_batched=True))
    else:
        J_y1 = []
        J_y2 = []
        for param in self.parameters():
            J_y1_i = jacobian(lhs1, param, I_N)[0]
            J_y2_i = jacobian(lhs2, param, I_N)[0]

            J_y1.append(J_y1_i)
            J_y2.append(J_y2_i)

    ### Compute the NTK matrix
    K  = []
    for j_i, [j1,j2] in enumerate(zip(J_y1, J_y2)):
        j1 = j1.view(N,-1)
        j2 = j2.view(N,-1)
        K_i = torch.mm(j1, j2.T)
        K.append(K_i)

        # move to RAM to offload VRAM
        if offload:
            J_y1[j_i] = j1.detach().cpu()
            J_y2[j_i] = j2.detach().cpu()
        else:
            J_y1[j_i] = j1.detach()
            J_y2[j_i] = j2.detach()

    K = torch.stack(K).sum(0)

    if offload:
        K = K.cpu()

    return K, J_y1, J_y2
```

## 5. Results
### 5.1 Result 1

Result 1 concerned primary result of the initial initialization of the NTK matrices for different frequency amplitudes. This result is shown in the figure below

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235214083-4e7d5811-3be4-4150-8dcc-00a2f9d4a21d.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 3: Initial NTK kernels for different frequency amplitudes</i>
</p>

However this result only shows the NTK at initial instance, the network is trained for $n = 10000$ epochs with 100 neurons this results in a clear showcase that the PINN will exhibit spectral bias towards lower-frequency components.

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235215525-40d66960-2b1e-486b-9c8c-6976310b535d.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 4: Solution and absolute error for 100 width network</i>
</p>

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235215871-66beecf0-4a13-4aec-8307-49d83e3448ce.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 5: Parameter and NTK difference over training time</i>
</p>

It can be observed from the figure above that the network requires more adaptation and change in parameters to learn the higher frequency components

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235216372-fe268615-b913-46f2-acc8-7e6ed02095bc.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 6: Convergence rate</i>
</p>

The figure above shows clear indication that the boundary layer convergence is lower and more fluctuating than the PDE residual. Indicating more trouble in capturing the underlying solution.

### 5.2 Result 2

For result 2, the PINN was investigated for several width and the reproduced main result is shown in the figures below.

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235222822-88366a95-a545-4973-b8ee-cdc60d5af616.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 6: Parameter and NTK difference over training time</i>
</p>

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235222740-2640ba72-df3d-47eb-aa40-2a6737eb01ea.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 7: NTK kernel change over time</i>
</p>

<p align="center">
  <img src="https://user-images.githubusercontent.com/17042562/235222970-c2dceaff-dc0b-4cf2-942e-4270e94c13b4.png" width="1000" alt="NTK initial"/>
  <br>
  <i> Figure 8: Solution for different widths</i>
</p>

The figures above show that for wider networks the parameters don't change as much over time, moreover as the network trains over time, the NTK matrix also convergences to a approximate constant, this is shown for all the layer widths, thus supporting the authors in that the NTK matrix will convergence to a constant kernel.

## 6. Experimentation 
### 6.1 Adam optimization
An interesting question that arises is how a different optimization strategy affects the training dynamics of the PINN and its associated NTK. The study employed Stochastic Gradient Ddescent (SGD), yet optimization methods incorporating momentum and RMSprop, such as Adam, can in some cases have faster convergence rates and lead to more optimal solutions. We implemented the Adam optimizer and compared its convergence rate with that of the vanilla SGD. The findings are illustrated below in Figure 5. 

<p align="center">
  <img src="https://user-images.githubusercontent.com/81443641/235205803-d2fa1f5a-4996-4dc2-88f8-12c83f3a807a.png" width="1000" alt="AdamvsSGD"/>
  <br>
  <i> Figure 9: Comparison of SGD and Adam Optimizers: Figure (a) illustrates the variation in parameter adjustments for both optimizers throughout all iterations, Figure (b) displays the progression of loss values across all iterations, and Figure (c) demonstrates the convergence rate for boundary and residual terms corresponding to each optimizer </i>
</p>

We can observe from Figure 5(a,b) that the Adam optimizer exhibits a greater relative parameter change and reaches a more optimal solution with reduced loss. Additionally, the loss progression trajectory throughout all iterations appears smoother for the Adam optimizer in comparison to SGD. This observation is consistent with the common understanding that the Adam optimizer is better at avoiding unstable fluctuations near the minimum, which is not the case with SGD. Additionally, Figure 5(c) reveals that Adam has a higher convergence rate for both boundary and residual terms, indicating that for this optimization problem and specific learning rate, Adam may be a superior optimizer.

### 6.2 Adaption algorithm

In this section some results of how the adaption algorithm adjusted the training are shown w.r.t. result 1 and result 2

#### Result 1
![Poisson1D_Epoch=10000_Optimizer=SGD_adapted_neurons_plot_1D](https://user-images.githubusercontent.com/17042562/235224215-6fcd6249-5582-4743-980d-f5ea48597488.png)
*Figure 10: PINN with adaptation algorithm for different frequency amplitudes*

![Poisson1D_Epoch=10000_Optimizer=SGD_adapted_neurons_plot_convergence_rate](https://user-images.githubusercontent.com/17042562/235224235-d05892da-6b5f-4fd1-a8f1-2ca3b37f42c1.png)
*Figure 11: PINN convergence rates*

#### Result 2
![Poisson1D_Epoch=10000_Optimizer=SGD_adapted_width_plot_1D](https://user-images.githubusercontent.com/17042562/235224436-94ad54e2-0fd9-4783-a118-bd8a7004baaf.png)
*Figure 12: PINN with adaption algorithm for different widths*

![Poisson1D_Epoch=10000_Optimizer=SGD_adapted_width_plot_convergence_rate](https://user-images.githubusercontent.com/17042562/235224449-cc933559-775f-4032-817d-c6a4ae348ba0.png)
*Figure 13: PINN convergence rate*

![Poisson1D_Epoch=10000_Optimizer=SGD_adapted_width_plot_NTK_change](https://user-images.githubusercontent.com/17042562/235224496-f48c899f-463a-4015-98bc-68e69a48ca4f.png)
*Figure 14: PINN NTK K convergence*

It can be seen that the algorithm works properly and adjusts to utilize the information gained through the NTK kernel. 

### 6.3 Viscious Burger's Equation

For this problem a dataset of 960 points is generated for the interior points ($N_{r}$) and 320 points for the initial and boundary conditions ($N_{b}$, $N_{i}$) as per the Latin Hypercube sampling method, at each epoch. To maintain a feasible amount of training, these 960 points are trained in batches and the backward gradients are accumulated before the optimisation step. 
The training is done using the Adamp Optimizer with a learning rate of 1e-5 for 80000 epochs. The PINN consist of 5 layers with 400 neurons each layer. 

| Experiment                         | Data points                 | Batch sizes                |
|------------------------------------|-----------------------------|----------------------------|
| No adaptation                      | Nr = 960 Nb = 320  Ni = 320 | Br = 320 Bb = 320 Bi = 320 |
| With adaptation                    | Nr = 960 Nb = 320  Ni = 320 | Br = 320 Bb = 320 Bi = 320 |
| With adaptation and uneven batches | Nr = 960 Nb = 64  Ni = 128  | Br = 320 Bb = 64 Bi = 128  |


#### Viscous Burger 1D - No adaptation 

https://github.com/ikbenali/ReproducibilityProject_DL/assets/17042562/0250757e-aa19-46ee-afef-f09b5910bffc

![ViscidBurger1D_noadaptation](https://github.com/ikbenali/ReproducibilityProject_DL/blob/main/Implementation_1/Burgers/output/figures/ViscidBurger1D/80000/Adam/ViscidBurger1D_plot_2D.png)

#### Viscous Burger 1D - With adaptation

https://github.com/ikbenali/ReproducibilityProject_DL/assets/17042562/4d8ee8bb-ca4e-4135-a0b2-62a3b0e2e784

![ViscidBurger1D_noadaptation](https://github.com/ikbenali/ReproducibilityProject_DL/blob/main/Implementation_1/Burgers/output/figures/ViscidBurger1D/80000/Adam/ViscidBurger1D_adapted_plot_2D.png)

#### Viscous Burger 1D - With adaptation & Uneven Batch sizes

https://github.com/ikbenali/ReproducibilityProject_DL/assets/17042562/9e1417a6-0ed8-48a8-afb5-1fb89b4726db

![ViscidBurger1D_noadaptation](https://github.com/ikbenali/ReproducibilityProject_DL/blob/main/Implementation_1/Burgers/output/figures/ViscidBurger1D/80000/Adam/ViscidBurger1D_adapted_unevenBatches_plot_2D.png)

It can be observed that despite the more fluctuating jump at each interval the NTK is re-computed, it converges back to a lower loss, with eventually resulting with a more accurate fit. 
There still exist pitfalls where there is a balancing act balancing act between suffient set of datapoints and batch size. If the batch size or dataset is too small, the adaptation algorithm can have negative weights resulting in unstable training behavior. To mitigate this issue, the weights have been clamped to not be negative and diminish from the loss function and thus the NTK. More investigation is required as to why this issue arises. 


# References

* [1] When and why PINNs fail to train: A neural tangent kernel perspective https://arxiv.org/abs/2007.14527
* [2] Solving Partial Differential Equations Using Deep Learning and Physical Constraints https://www.mdpi.com/2076-3417/10/17/5917#
* [3] Fast and Easy Infinitely Wide Networks with Neural Tangents https://ai.googleblog.com/2020/03/fast-and-easy-infinitely-wide-networks.html
* [4] Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations https://arxiv.org/abs/1711.10561
* [5] Neural Tangent Kernel: Convergence and Generalization in Neural Networks https://arxiv.org/abs/1806.07572

