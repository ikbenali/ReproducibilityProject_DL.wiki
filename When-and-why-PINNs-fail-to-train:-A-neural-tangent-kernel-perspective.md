# CS4240: Reproducibility project - When and why PINNs fail to train: A neural tangent kernel perspective

## Introduction
Physics-informed Neural Network (PINN) concerns the application of neural networks that are trained
to solve partial differential equations as a supervised learning task and respecting the law of physics
defined by the PDE and its conditions. Much application and research has been done with empirical
success, but not much research has been done to investigate of how these constrained neural networks
behave during training and why such models sometimes fail to train at all. The paper chosen for
the reproducibility project investigates the reason as to why Physics informed neural network have a
difficulty to train through the lens of Neural Tangent Kernel (NTK) theory. In this reproducibility plan
reference to this paper will be made as the authors of this paper. All information found is referenced
or otherwised attributed to the paper itself.

## Background Theory/Understanding

![Figure 1: PINN architecture](https://user-images.githubusercontent.com/49863088/234296670-148c0f39-8877-471a-a701-5faf95cbc138.png)
<p align="center">
 <i> Figure 1: PINN architecture </i>
</p>  

A PINN, shown in Figure 1 , learns to approximate the solution u(x) by a (deep) Neural Network (NN)
N (x, t, θ) with parameters θ, which is a collection of all parameters in the network, for a non-linear
Partial Differential Equation (PDE) with the following general form:

<p align="center"> <i><b>L[u](x, t) = f (x, t), ∀x ∈ Ω</b></i> </p> 
<p align="center"><i><b>u(x, t) = g(x, t), t ∈ [0, T ], x ∈ ∂Ω</b></i> <p align = "right"> (1b)</p> </p> 

Where **_L_** is a differential operator and **_u(x)_** is the unknown solution with **_x = (x1, x2, ..., xd)_** in bounded
domain **_Ω_**. For time-dependent problems, time **_t_** is considered as an additional coordinate **_x_** and **_Ω_**
denotes the spatio-temporal domain. The functions **_f(x, t)_**, **_g(x, t)_** define the source/forcing function,
boundary condition of the PDE respectively.
The training of the network **_N(x, t, θ)_**, is a supervised learning process through an adaption of its
parameters **_θ_** with respect to the the physical laws of the PDE. These physical laws are incorporated
as a composite loss function as shown by:
<p align="center"> <i><b>L(θ) = Lr(θ) + Lb(θ)</b></i></p>
Where **_Lr_** denotes the loss of PDE residual, **_Lr_** denotes the loss of w.r.t. to the boundary
condition.

                                                 
* PINN + NTK theory, very short and brief. Just put main equations and figures and that's it






## Reproducibility goals
Brief bullet points of what we'll reproduce

### Replication goals
* Need to reproduce fig 1 and fig 2 of the paper
* What do these results mean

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

