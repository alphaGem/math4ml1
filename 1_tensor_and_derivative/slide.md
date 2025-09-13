---
author: "Y. Chen"

date: "2025-09-06"

---


```python
import torch
torch.manual_seed(0)

import torch.nn.functional as F
```

### Tensor and Derivative

Table of contents:

- Linear space, Tensor space, Tensor shape, Indexing

- Linear function, Multilinear function, Einstein sum

- Multivariable derivative as a linear approximation

- Shape of Jacobian, Shape of Hessian

- Examples of calculation

### Notations

Scalar: Italian $a$.

Vector: Bold $\mathbf{a}$.

Matrix or Tensors: Bold capital $\mathbf{A}$.

Kronecker delta: $\delta_{ij} = \begin{cases}1, i=j\\0, i\neq j\end{cases}$. It is technically a identity matrix and nothing but a tool to re-index our tensors.

If we have $A_{ik}$ but we don't want to index by $ik$, we want to index by $jk$, we can rewrite it as $\sum_{j}\delta_{ij}A_{jk}$.

### Linear space

\pause
 All our indices will be $1$-indexed, but in `torch` all the indices are $0$-indexed, please note that.

\pause
 $\mathbb{R}^n$ is one of the most commonly used linear space over $\mathbb{R}$. $\mathbb{R}^n$ has a dimensionality of $n$, which means that its basis always have $n$ vectors. 

\pause
 **One hot vectors**: We will use $\mathbf{e}_i$ to represent $(0,\ldots,0,1,0,\ldots,0)$ where the $i$-th entry is $1$. $\{\mathbf{e}_i\}_{i=1}^n$ is the **canonical basis** of $\mathbb{R}^n$.

\pause



```python
n=5
e_0 = F.one_hot(torch.tensor(0), num_classes=n)
print(f"e_0: {e_0}")
e_3 = F.one_hot(torch.tensor(3), num_classes=n)
print(f"e_3: {e_3}")
```

    e_0: tensor([1, 0, 0, 0, 0])
    e_3: tensor([0, 0, 0, 1, 0])
    

### Cartesian product of linear spaces

\pause
 Asssume that we have two linear spaces: $V_1=\mathbb{R}^n$ and $V_2=\mathbb{R}^m$.

\pause
 The **Cartesian product** of them, $V=V_1\times V_2$ has a dimensionality of $n+m$. Intuitively, if we treat $\mathbb{R}$ like a number, $\mathbb{R}^n\times \mathbb{R}^m=\mathbb{R}^{n+m}$ follows the standard rule of algebra.

\pause
 We can naturally introduce a bijection from $\mathbb{R}^n\times \mathbb{R}^m$ to $\mathbb{R}^{n+m}$ using concatenation:

$$(v_1, v_2)\mapsto (x_{11}, \ldots, x_{1n}, x_{21}, \ldots, x_{2m})$$ where $$v_1=(x_{11}, \ldots, x_{1n}), v_2=(x_{21}, \ldots, x_{2m})$$

### Cartesian product of linear spaces

In torch, the Cartesian product can be implemented using `torch.cat`:


```python
# Example vectors
v1 = torch.randn(5)  # Vector in R^5
v2 = torch.randn(3)  # Vector in R^3
# Cartesian product via concatenation
v = torch.cat((v1, v2), dim=0)  # Resulting vector in R^8
print("v1:", v1)
print("v2:", v2)
print("Concatenated v:", v)
print("Shape:", v.shape)

```

    v1: tensor([ 1.5410, -0.2934, -2.1788,  0.5684, -1.0845])
    v2: tensor([-1.3986,  0.4033,  0.8380])
    Concatenated v: tensor([ 1.5410, -0.2934, -2.1788,  0.5684, -1.0845, -1.3986,  0.4033,  0.8380])
    Shape: torch.Size([8])
    

### Tensor Indexing

\pause
 A **tensor** can be considered a multidimensional array. A tensor $\mathbf{T}$ with shape $(N_1, N_2, \ldots, N_s)$ maps an index $(n_1, n_2, \ldots, n_s)$ to a real number $\mathbf{T}_{n_1, n_2, \ldots, n_s}$, where $n_i \in \{1, \dots, N_i\}$.  

\pause
 We can also **slice** the tensor: specifying a fixed index in a dimension removes that dimension. If all indices are fixed, the result is a single number. '$:$' is a placeholder if we don't slice in a dimension.

**Example:** Suppose $\mathbf{T}$ has shape $(B, C, N, M)$. If we define $$\mathbf{T}' = \mathbf{T}_{3,2,:,:}$$ then $\mathbf{T}'$ has shape $(N, M)$, and its entries satisfy $$\mathbf{T}'_{n,m} = \mathbf{T}_{3,2,n,m}$$


### Tensor indexing

This is an example of how we do tensor indexing in torch.


```python
# A tensor shaped (16, 3, 4, 5)
B,C,N,M = 16,3,4,5
tensor = torch.randn(B,C,N,M)
tensor_slice = tensor[3,2,:,:]
assert tensor_slice.shape == (N,M)
assert tensor_slice[1,2] == tensor[3,2,1,2]
```

### Shape of a tensor

\pause
 A tensor with shape $(N_1, \ldots, N_s)$ has an **order** of $s$.

We denote the space of all tensors shaped $(N_1, N_2, \ldots, N_s)$ as $\mathbb{R}^{N_1\times\ldots\times N_s}$.

\pause
 A vector in $\mathbb{R}^{N}$ is a tensor of shape $(N,)$. A matrix in $\mathbb{R}^{N\times M}$ is a tensor of shape $(N,M)$. Scalar is a tensor of shape $(,)$, because it maps "nothing" to a real number, and has an order of $0$. 

\pause
 If we understand a tensor as a function that takes several integers as input and a real number as output, then the shape of the tensor is the length of the argument list. A scalar has an empty argument list.

### Shape of a tensor

This is an example of tensor shapes in torch.


```python
# Vector in R^4
vector = torch.tensor([1,2,3,4])
# Matrix in R^{3×4}
matrix = torch.tensor([
    [1,2,3,4],
    [5,6,7,8],
    [9,10,11,12]
])
# Scalar
scalar = torch.tensor(0.0)
print(f"vector shape: {vector.shape}")
print(f"matrix shape: {matrix.shape}")
print(f"scalar shape: {scalar.shape}")
```

    vector shape: torch.Size([4])
    matrix shape: torch.Size([3, 4])
    scalar shape: torch.Size([])
    

### Shape of a tensor

This is an example about how the shapes can be different even if the content is the same.


```python
# Scalar
scalar = torch.tensor(0.0)
# Vector in R^1
vector_not_scalar = torch.tensor([0.0])
# Matrix in R^{1×1}
matrix_not_scalar = torch.tensor([[0.0]]) 
print(scalar.shape)
print(vector_not_scalar.shape)
print(matrix_not_scalar.shape)
```

    torch.Size([])
    torch.Size([1])
    torch.Size([1, 1])
    

### Manipulating tensor shapes in torch


```python
# .item returns the value of a single-element tensor as a standard Python number
t = torch.tensor([1.0])
print(t.item())
```

    1.0
    


```python
# .squeeze removes all the dimensions of size 1
t = torch.tensor([1.0])
print(t.squeeze()) # shape: (1,) -> ()
```

    tensor(1.)
    


```python
# .unsqueeze adds a dimension of size 1
t = torch.tensor([1.0, 2.0, 3.0])
print(t.unsqueeze(1)) # shape: (3,) -> (3, 1)
```

    tensor([[1.],
            [2.],
            [3.]])
    

### Manipulating tensor shapes in torch


```python
# .transpose permutes the dimensions of a tensor
t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(t.transpose(0, 1))
```

    tensor([[1., 3.],
            [2., 4.]])
    


```python
# .reshape changes the shape of a tensor
print(t.reshape(4)) # shape: (2, 2) -> (4,)
```

    tensor([1., 2., 3., 4.])
    

### Linear Function

We have a linear space $V$ over field $\mathbb{F}$.

A linear function on $V$, $f:V\to \mathbb{F}$ has the following properties:

1. Additivity: $f(\mathbf{u}+\mathbf{v})=f(\mathbf{u})+f(\mathbf{v})$.

2. Homogeneity: $f(\alpha \mathbf{u})=\alpha f(\mathbf{v})$.

### Representation of Linear Function

Let's say we are studying $\mathbb{R}^n$. How should we represent a linear function $f: \mathbb{R}^n\to \mathbb{R}$?

\pause
 Naturally we think of this way: $f(\mathbf{e}_1), f(\mathbf{e}_2), \ldots, f(\mathbf{e}_{n})$ will determine the behaviour of $f$: $$\begin{aligned}f(\mathbf{x})&=f\left(\sum_{i=1}^n x_i\mathbf{e}_i\right)\\&=\sum_{i=1}^n x_if(\mathbf{e}_i)\end{aligned}$$

\pause
 Hence, we have $f(\mathbf{x})=\mathbf{f} \mathbf{x}$, where $\mathbf{f}=(f_1, \ldots, f_{n})\in(\mathbb{R}^n)^*$ is a row vector and $f_i=f(\mathbf{e}_i)$.

### Bilinear Function

We have two linear spaces $V$ and $W$ over field $\mathbb{R}$. $V$ has a dimensionality of $n$, and for $W$ it is $m$. A bilinear function defined on them is $$f: V\times W\to \mathbb{R}$$

Here, with any fixed $\mathbf{x}^*\in V$, we have $f(\mathbf{x}^*, -): W\to \mathbb{R}$ is a linear function on $W$, and the same applies for $f(-, \mathbf{y}^*): V\to \mathbb{R}$.

\pause
 A commonly seen bilinear function is the inner product: $\langle-,-\rangle: \mathbb{R}^n\times \mathbb{R}^n\to \mathbb{R}$. Let's verify that it is a bilinear function.

\pause
 Additivity w.r.t. $V$: $\langle \mathbf{x}_1+\mathbf{x}_2, \mathbf{y}\rangle =\langle \mathbf{x}_1, \mathbf{y}\rangle + \langle\mathbf{x}_2, \mathbf{y}\rangle$.

\pause
 Homogeneity w.r.t. $V$: $\langle \alpha\mathbf{x}, \mathbf{y}\rangle =\alpha\langle \mathbf{x}, \mathbf{y}\rangle$

\pause
 For $W$ the same. Actually this is a symmetric bilinear function.

### Representation of bilinear function

Let's denote the basis of $V$ as $\{\mathbf{e}_{i}\}_{i=1, \ldots, n}$, and the basis of $W$ as $\{\mathbf{w}_{j}\}_{j=1, \ldots, m}$.

\pause
 More generally, like linear functions, we can characterize a bilinear function with $\{f(\mathbf{e}_{i}, \mathbf{w}_{j})\}_{i,j}$.

\pause
 Actually, given the standard basis, we can have a matrix $\mathbf{A}$ where $a_{ij}=f(\mathbf{e}_{i}, \mathbf{w}_{j})$, and $$\begin{aligned}f(\mathbf{x}, \mathbf{y})&=f\left(\sum_{i=1}^{n} x_i\mathbf{e}_i, \sum_{j=1}^{m} y_j\mathbf{w}_j\right)\\&=\sum_{i=1}^{n}\sum_{j=1}^{m} x_i  y_j f(\mathbf{e}_i, \mathbf{w}_j)\\&=\sum_{i=1}^{n}\sum_{j=1}^{m} x_i  y_j a_{ij}\\&=\mathbf{x}^\top \mathbf{A} \mathbf{y}\end{aligned}$$

### Multilinear Funciton

Now things get a bit more tricky. We have $d$ linear spaces $V_1, \ldots, V_r$ over field $\mathbb{F}$. A multilinear function defined on them is $$f: V_1, \ldots, V_r\to \mathbb{F}$$ Here, with any fixed $\mathbf \{x_j^*\}_{j\neq i}$, we have $f(x_1^*, \ldots, x_{i-1}^*, -, x_{i+1}^*, \ldots, x_r^*): V_i\to \mathbb{F}$ is a linear function on $V_i$.

\pause
 Here, we can represent the multilinear function in the following way given the standar basis: we can use a tensor $\mathbf A$ of shape $(n_1, n_2, \ldots, n_r)$ to represent the multilinear function where $a[i_1, i_2, \ldots, i_r]=f(\mathbf{e}_{i_1}, \ldots, \mathbf e_{i_r})$.

\pause
 So, given a basis, a tensor is the representation fo a multilinear function. partially applying a one-hot vector to the multilinear function is equivalent to indexing on that dimension for that tensor.

### Einstein Notation

Einstein notation is a useful notation to save the life of physicists.

In this slide, we denote einsum like the following format:

$$\underbrace{\mathbf{Y}}_{(B,N,P)}=\mathop{\mathrm{einsum}}\limits_{bij,jk\to bik}(\underbrace{\mathbf{T}}_{(B,N,M)}, \underbrace{\mathbf{X}}_{(M,P)})$$

This is not a standard convention, but it can be useful on the scratch paper.

There are four key rules for how indices behave.

### 1. Summed Indices (Dummy Indices)

Indices that appear multiple times in the input pattern but **do not appear** in the output pattern are summed over (contracted).

**Example:**  
$$\underbrace{\mathbf{Y}}_{(N,P)}=\mathop{\mathrm{einsum}}\limits_{n m, m p\to n p}(\underbrace{\mathbf{A}}_{(N,M)}, \underbrace{\mathbf{B}}_{(M,P)})$$

- Index `m` appears in both inputs but not in output → summed over  
- This performs matrix multiplication: $Y_{np} = \sum_m A_{nm} B_{mp}$

<img src="img/bnm,mp-bnp.png" alt="bnm,mp-bnp" style="width:50vw;">


### 2. Preserved Indices (Free Indices)

Indices that appear multiple times in the input pattern **and also appear** in the output pattern are preserved across the operation.

**Example:**  
$$\underbrace{\mathbf{Y}}_{(B,N,P)}=\mathop{\mathrm{einsum}}\limits_{b n m, b m p\to b n p}(\underbrace{\mathbf{A}}_{(B,N,M)}, \underbrace{\mathbf{B}}_{(B,M,P)})$$

- Index `b` appears in both inputs and in the output → preserved (batch dimension)  
- Index `m` appears in both inputs but not output → summed over  
\pause
 This is equivalent to batched matrix multiplication: $\mathbf{Y}_{b,:,:}=\mathbf{A}_{b,:,:}\mathbf{X}_{b,:,:}$.

![](img/matmul.png)


### 3. Direct Indices

Indices that appear only once in the input pattern and once in the output pattern are **directly transferred**.

**Example:**  
$$\underbrace{\mathbf{B}}_{(M,N)}=\mathop{\mathrm{einsum}}\limits_{n m\to m n}(\underbrace{\mathbf{A}}_{(N,M)})$$

- Both `n` and `m` appear once in input, once in output → tensor transpose: $B_{mn} = A_{nm}$


### 4. Broadcasted Indices

Indices that appear in the output pattern but **do not appear** in the input pattern (or appear only in some inputs) are **broadcasted**.

**Example:**  
$$\underbrace{\mathbf{C}}_{(N,M)}=\mathop{\mathrm{einsum}}\limits_{n,m\to n m}(\underbrace{\mathbf{a}}_{(N)}, \underbrace{\mathbf{b}}_{(M)})$$

- Creates outer product by broadcasting: $C_{nm} = a_n \cdot b_m$

### Conclusion on indices in Einstein notation

We can classify indices by two properties:  
1. **How many times they appear in the input (LHS)**  
2. **Whether they appear in the output (RHS)**  

| LHS | Appears on RHS = 0 | Appears on RHS = 1 |
|---|--------------------------|--------------------------|
| **0** | Invalid (index never defined) | Invalid (cannot output an undefined index) |
| **1** | Invalid (discard the dimension without summation) | **Direct/Broadcasted index** (carried over directly) |
| **2** | **Summed index** (contracted) | **Preserved index** (e.g. batch dimension) |



### Einstein Notation


```python
B, N, M, P = 2, 30, 42, 56
A = torch.randn(B, N, M)
X = torch.randn(B, M, P)
Y = torch.einsum("b n m, b m p -> b n p", A, X)

assert Y.shape == (B, N, P)
assert Y[0,0,0].allclose(torch.dot(A[0,0,:], X[0,:,0]))

```

### Einstein notation

$$\mathbf{A}@\mathbf{X}=\mathbf{A}_{\ldots,n,m}\mathbf{X}_{\ldots,m,p}$$


```python
B, N, M, P = 2, 30, 42, 56
A = torch.randn(B, N, M)
X = torch.randn(B, M, P)
Y = A@X

# @ is equivalent to einsum with
# "... n m, ... m p -> ... n p"
assert Y.shape == (B, N, P)
```

### Indexing by Einstein notation

Q: how do you index by using Einstein notation?

\pause
 A: Apply Einstein sum between a one-hot vector indicating the index and a tensor.

\pause
 For example, $\mathbf{T}$ is shaped $(B,C,N,M)$, given $(b,n,m)$, we want to get $\mathbf{T}_{b,:,n,m}$, then we can have


```python
B,C,N,M = 20,30,40,50
t = torch.randn(B,C,N,M)
idx = torch.zeros(B,N,M)
idx[3,5,7] = 1
s = torch.einsum("b c n m, b n m -> c", t, idx.float())
assert s.shape == (C,)
assert s.allclose(t[3,:,5,7])
```

### Different views of a tensor

As we have discussed above, a tensor can be viewed as the representation of a multilinear function mapping from $\mathbb{R}^{N_1, \ldots, N_r}$ to $\mathbb{R}$.

\pause
 Actually, given the einsum operation, we now have more ways to understand a tensor.

### Different views of a tensor - 1

For example, a tensor shaped $(B,N,M)$ can be viewed as the representation of:

$$
\begin{aligned}
\mathbb{R}^{B\times N\times M}&\to \mathbb{R}\\
\mathbf{T}&\mapsto \sum_{b=1}^B \sum_{n=1}^N \sum_{m=1}^M A_{b n m}\,T_{b n m}
\end{aligned}
$$

Or in another word, `einsum("b n m, b n m -> ", A, X)`


### Different views of a tensor - 2

For example, a tensor shaped $(B,N,M)$ can be viewed as the representation of:

$$
\begin{aligned}
\mathbb{R}^{B\times N}&\to \mathbb{R}^M\\
\mathbf{X}&\mapsto \Big( \sum_{b=1}^B \sum_{n=1}^N A_{b n m}\,X_{b n} \Big)_{m=1}^M
\end{aligned}
$$

Or in another word, `einsum("b n m, b n -> m", A, X)`


### Different views of a tensor - 3

For example, a tensor shaped $(B,N,M)$ can be viewed as the representation of:

$$
\begin{aligned}
\mathbb{R}^{B\times M}&\to \mathbb{R}^N\\
\mathbf{X}&\mapsto \Big( \sum_{b=1}^B \sum_{m=1}^M A_{b n m}\,X_{b m} \Big)_{n=1}^N
\end{aligned}
$$

Or in another word, `einsum("b n m, b m -> n", A, X)`


### Different views of a tensor - 4

For example, a tensor shaped $(B,N,M)$ can be viewed as the representation of:

$$
\begin{aligned}
\mathbb{R}^{B}&\to \mathbb{R}^{N\times M}\\
\mathbf{w}&\mapsto \Big( \sum_{b=1}^B w_b\,A_{b n m} \Big)_{n=1,\dots,N;\,m=1,\dots,M}
\end{aligned}
$$

Or in another word, `einsum("b n m, b -> n m", A, X)`


### Derivatives as linear approximations

Assume that we have a fucntion $f$. Then we have $$f(\mathbf{x}_0+\Delta\mathbf{x})\approx f(\mathbf{x}_0)+\nabla \mathbf{f}(\mathbf{x}_0)\Delta\mathbf{x}$$

where $\nabla \mathbf{f}(\mathbf{x}_0)\in  \mathbb{R}^{m\times n}$ is a matrix representing the total derivative of $f$ at $\mathbf{x}_0$, which is a linear function.

### Derivatives as linear approximation

Now, let's consider the case when $\mathbf{x}_0\in \mathbb{R}^{N_1\times N_2\times \ldots N_s}$ is a tensor, and $\mathbf{f}(\mathbf{x})\in \mathbb{R}^{M_1\times M_2\times \ldots M_t}$ is also a tensor. What is the shape of $\nabla \mathbf{f}(\mathbf{x}_0)$?

\pause
 It is a linear function from $\mathbb{R}^{N_1\times N_2\times \ldots N_s}$ to $\mathbb{R}^{M_1\times M_2\times \ldots M_t}$, so naturally the Jacobian would have a shape $(M_1,\ldots M_t, N_1, \ldots , N_s)$, i.e. **two shapes concacentated**, and the rule is then $$f(\mathbf{x}_0+\Delta\mathbf{x})\approx f(\mathbf{x}_0)+\mathrm{einsum}(\nabla \mathbf{f}(\mathbf{x}_0), \Delta\mathbf{x})$$

Where the einsum has indices $$m_1\ ...\ m_t\ n_1\ ...\ n_s, n_1\ ...\ n_s \to m_1\ ...\ m_t$$

\pause
 There is a way to understaind why this einsum is correct: if flatten the tensors, then the Jacobian is a matrix of shape $M\times N$ where $M=\prod_{j=1}^t M_j, N=\prod_{i=1}^s N_i$ being the flattened shape, so the number of parameters match. This einsum is just a compressed way to express ``flatten$\to$matmul$\to$reshape''.

### Shape of Jacobian

Let's take some concrect examples here.

| Case                         | Function                              | Variable Shape                  | Derivative Shape                       |
|------------------------------|---------------------------------------|----------------------------------|----------------------------------------|
| vector$\to$scalar  | $f: \mathbb{R}^n \to \mathbb{R}$   | $\mathbf{x} \in \mathbb{R}^n$         | $\color{red}{\frac{\mathrm{d}f}{\mathrm{d}\mathbf{x}} \in \mathbb{R}^{1\times n}}$    |
| vector$\to$vector   | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{x} \in \mathbb{R}^n$         | $\frac{\mathrm{d}\mathbf{f}}{\mathrm{d}\mathbf{x}} \in \mathbb{R}^{m \times n}$ |
| matrix$\to$scalar  | $f: \mathbb{R}^{p \times q} \to \mathbb{R}$ | $\mathbf{W} \in \mathbb{R}^{p \times q}$ | $\frac{\mathrm{d}f}{\mathrm{d}\mathbf{W}} \in \mathbb{R}^{p \times q}$ |
| matrix$\to$vector   | $\mathbf{f}: \mathbb{R}^{p \times q} \to \mathbb{R}^m$ | $\mathbf{W} \in \mathbb{R}^{p \times q}$ | $\frac{\mathrm{d}\mathbf{f}}{\mathrm{d}\mathbf{W}} \in \mathbb{R}^{m \times p \times q}$ |
| vector$\to$matrix   | $\mathbf{F}: \mathbb{R}^n \to \mathbb{R}^{p \times q}$ | $\mathbf{x} \in \mathbb{R}^n$         | $\frac{\mathrm{d}\mathbf{F}}{\mathrm{d}\mathbf{x}} \in \mathbb{R}^{p \times q \times n}$ |



### Chain rule

Let's consider this question: we have function $g(\mathbf{x})=f(\mathbf{y}(\mathbf{x}))$, How do we calculate $\nabla g$?

$$
\begin{aligned}
g(\mathbf{x}+\mathbf{h})
&\;\approx\;
f[\; \underbrace{\mathbf{y}(\mathbf{x}+\mathbf{h})}_{\in \mathbb{R}^m} \;] \\[6pt]
&\;\approx\;
f\!\Big[\;\underbrace{\mathbf{y}(\mathbf{x})}_{\in\mathbb{R}^m}
\;+\;\underbrace{\nabla \mathbf{y}(\mathbf{x})}_{\in\mathbb{R}^{m\times n}}
\;\underbrace{\mathbf{h}}_{\in\mathbb{R}^n}\;\Big] \\[6pt]
&\;\approx\;
\underbrace{f(\mathbf{y}(\mathbf{x}))}_{\in\mathbb{R}}
\;+\;\underbrace{\nabla f(\mathbf{y}(\mathbf{x}))}_{\in\mathbb{R}^{1\times m}}
\;\underbrace{\nabla \mathbf{y}(\mathbf{x})}_{\in\mathbb{R}^{m\times n}}
\;\underbrace{\mathbf{h}}_{\in\mathbb{R}^n} \\[6pt]
&\;\approx\;
\underbrace{g(\mathbf{x})}_{\in\mathbb{R}}
+\;\underbrace{\nabla f(\mathbf{y}(\mathbf{x}))}_{\in\mathbb{R}^{1\times m}}
\;\underbrace{\nabla \mathbf{y}(\mathbf{x})}_{\in\mathbb{R}^{m\times n}}
\;\underbrace{\mathbf{h}}_{\in\mathbb{R}^n} \\[6pt]
\\
g(\mathbf{x}+\mathbf{h})
&\;\approx\;
\underbrace{g(\mathbf{x})}_{\in\mathbb{R}}
+\;\quad\quad
\underbrace{\nabla g(\mathbf{x})}_{\in\mathbb{R}^{1\times n}}
\;\quad\quad\underbrace{\mathbf{h}}_{\in\mathbb{R}^n}
\end{aligned}
$$

Or, if we use the $\frac{\mathrm{d}}{\mathrm{d}\mathbf{x}}$ language, we have $$
\underbrace{\frac{\mathrm{d}g}{\mathrm{d}\mathbf{x}}}_{1\times n}
\;=\;
\underbrace{\frac{\mathrm{d}g}{\mathrm{d}\mathbf{y}}}_{1 \times m}
\;\underbrace{\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathbf{x}}}_{m \times n}$$

### Generalization of chain rule in tensor cases

Suppose that we have three tensors, $\mathbf{x},\mathbf{y},\mathbf{z}$. Their shapes are $S_x, S_y, S_z$, all being lists. Then

$$\underbrace{\frac{\mathrm{d}\mathbf{z}}{\mathrm{d}\mathbf{x}}}_{S_z\ S_x}=\mathrm{einsum}(\underbrace{\frac{\mathrm{d}\mathbf{z}}{\mathrm{d}\mathbf{y}}}_{S_z\ S_y},\underbrace{\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathbf{x}}}_{S_y\ S_x})$$

where shapes like $S_z\ S_y$ simply means concacentating the shape lists. The indices for einsum is $S_z\ S_y, S_y\ S_x\to S_z\ S_x$

### Shape of Hessian

We have already know that $f$ is $\mathbb{R}^n\to \mathbb{m}$, and $\nabla f$ is a function $\mathbb{R}^n\to \mathbb{R}^{m\times n}$. Then, $\nabla^2 f$ is a function $\mathbb{R}^n\to \mathbb{R}^{m\times n\times n}$. This is nothing special but the direct application of the rule of shapes of Jacobians in the last page.

### Calculation Example

Let's consider this example: we have a linear layer $\mathbf{y}=\mathbf{Ax}$, and $\mathbf{x}\in\mathbb{R}^n,\mathbf{y}\in \mathbb{R}^{m}$. We have already known $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}$. We want to calculate $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{A}}$ to optimize $\mathbf{A}$.

\pause
 1. What is the shape of $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}$? The shape is $(1, m)$.

\pause
 2. What is the shape of $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{A}}$? The shape is $(1, m, n)$.

\pause
 3. What is the shape of $\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathbf{A}}$? What is the value?

\pause
 The shape is $(m, m, n)$. The value is $\delta_{ij}x_k$

because $$\begin{aligned}\frac{\partial y_{i}}{\partial A_{jk}}&=\frac{\partial}{\partial A_{jk}}\sum_{\ell}A_{i\ell}x_{\ell}\\&=\sum_{\ell}\frac{\partial}{\partial A_{jk}}A_{i\ell}x_{\ell}\\&=\sum_{\ell}\delta_{ij}\delta_{k\ell}x_{\ell}\\&=\delta_{ij}x_k\end{aligned}$$


### Calculation Example

Let's consider this example: we have a linear layer $\mathbf{y}=\mathbf{Ax}$, and $\mathbf{x}\in\mathbb{R}^n,\mathbf{y}\in \mathbb{R}^{m}$. We have already known $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}$. We want to calculate $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{A}}$ to optimize $\mathbf{A}$.

1. $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}$ shaped $(1, m)$.

2. $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{A}}$ shaped $(1, m, n)$.

3. $\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathrm{A}}$ shaped $(m, m, n)$. The value is $\left(\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathbf{A}}\right)_{ijk}=\delta_{ij}x_k$.

4. How do we use the chain rule? $$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathrm{A}}=\mathop{\mathrm{einsum}}\limits_{i,ijk\to jk}\left(\underbrace{\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}}_{(1, m)}\;,\;\underbrace{\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}\mathrm{A}}}_{(m,m,n)}\right)$$ $$\left(\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathrm{A}}\right)_{jk}=\sum_{i}\left(\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}\right)_i\delta_{ij}x_k=\left(\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\mathbf{y}}\right)_j x_k$$
