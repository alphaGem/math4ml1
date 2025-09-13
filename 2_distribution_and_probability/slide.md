### Table of content

- Functions: pdf and cdf
- Expectation and (co)variance
- Heavy tail distribution
- Martingale strategy
- Bayesian
- Logits
- Classical examples

### PMF / PDF

A random variable $X$ on a measurable set $S \subseteq \mathbb{R}^n$ can be  

**Discrete**: probability mass function (PMF) $p: S \to [0,1]$ satisfying $$\sum_{x \in S} p(x) = 1$$  

**Continuous**: probability density function (PDF) $f: S \to \mathbb{R}_{\ge 0}$ satisfying $$\int_{S} f(\mathbf{x})\, \mathrm{d}\mathbf{x} = 1$$  

\pause
 Probabilities are computed as $$\mathbb{P}(X \in A) = \sum_{x \in A} p(x)$$ or $$\mathbb{P}(X \in A) = \int_A f(\mathbf{x})\, \mathrm{d}\mathbf{x}$$  

---

### Marginal distribution

Given joint distribution of $(X,Y)$:  

**Discrete**: $$p_X(x) = \sum_y p(x,y), \qquad p_Y(y) = \sum_x p(x,y)$$  

**Continuous**: $$f_X(x) = \int_{\mathbb{R}} f(x,y)\,\mathrm{d}y, \qquad 
f_Y(y) = \int_{\mathbb{R}} f(x,y)\,\mathrm{d}x$$  

\pause
 In higher dimensions, marginalization is done by summing/integrating over all other coordinates.

---

### Independent variables

Random variables $X$ and $Y$ are **independent** if and only if the joint factorizes:  

**Discrete**:  
$$p(x,y) = p_X(x)\,p_Y(y)$$  

**Continuous**:  
$$f(x,y) = f_X(x)\,f_Y(y)$$  

\pause
 Equivalently, for all measurable sets $A\subseteq \mathbb{R},B\subseteq \mathbb{R}$: $$\mathbb{P}(X \in A, Y \in B) = \mathbb{P}(X \in A)\,\mathbb{P}(Y \in B)$$  

\pause
 Independence generalizes to $n$ variables.

---

### CDF

The cumulative distribution function (CDF) of a real random variable $X$ is $$F_X(x) = \mathbb{P}(X \leq x) = \int_{-\infty}^x f(t)\,\mathrm{d}t$$  

\pause
 In $\mathbb{R}$, $$\mathbb{P}(a \leq X < b) = F_X(b) - F_X(a)$$  

\pause
 In $\mathbb{R}^n$, the CDF is $$F(x_1,\dots,x_n) = \mathbb{P}(X_1 \leq x_1, \dots, X_n \leq x_n)$$  

\pause
 Closed-form CDFs are often unavailable, so one typically relies on PMF/PDF and sums/integrals.




### Classical Examples

- Three door problem

- Simpson's paradox

- Prosecutor's fallacy

### Three door problem

You are playing a game with $3$ doors. One has a prize of $300$ dollars behind it and the other two have no prize behind it. Now you have made the choice. After your choice, say door $1$, the host opens a door that is not your choice without the prize, say door $3$. Now you have a chance to pay some fee to change to door $2$. How much would you like to pay at most?

### Three door problem

Changing for free is always better:

$$\mathbb{P}(X=1)=\frac{1}{3}$$

$$\begin{aligned}\mathbb{P}(X=2)=&\mathbb{P}(X=2\mid X=1)\mathbb{P}(X=1)\\&+\mathbb{P}(X=2\mid X\neq 1)\mathbb{P}(X\neq 1)\\=&0\times \frac{1}{3}+1\times \frac{2}{3}\\=&\frac{2}{3}\end{aligned}$$

### Three door problem

Actually, because the expected return of not changing is $100$ and the expected return of changing is $200$, you will want to pay some fee to change as long as the fee does not exceed $100$.

### Three door problem: variant

You are playing a game with $3$ doors. One has a prize of $300$ dollars behind it and the other two have no prize behind it. Now you have made the choice. After your choice, say door $1$, a monkey randomly opens a door that is not your choice, say door $3$. You found that there is no prize in it. Now you have a chance to pay some fee to change to door $2$. How much would you like to pay at most?

### Three door problem: variant

$$\mathbb{P}(X=1\mid X\neq 3)=\frac{1/3}{2/3}=\frac{1}{2}$$

$$\begin{aligned}\mathbb{P}(X=2\mid X\neq 3)=&\mathbb{P}(X=2\mid X=1\land X\neq 3)\mathbb{P}(X=1\mid X\neq 3)\\&+\mathbb{P}(X=2\mid X\neq 1\land X\neq 3)\mathbb{P}(X\neq 1\mid X\neq 3)\\=&0\times \frac{1}{2}+1\times \frac{1}{2}\\=&\frac{1}{2}\end{aligned}$$

### Three door problem: variant

The core difference here is $$\mathbb{P}(X=1\mid X\neq 3) \stackrel{?}{=} \mathbb{P}(X=1)$$

Given that $$\mathbb{P}(X=1\mid X\neq 3)=\frac{\mathbb{P}(X=1\land X\neq 3)}{\mathbb{P}(X\neq 3)}=\frac{\mathbb{P}(X=1)}{\mathbb{P}(X\neq 3)}$$

The problem is then whether $\mathbb{P}(X\neq 3)=1$.

In the original three door problem, this is true because the host tells you so. However, in the second problem, $\mathbb{P}(X\neq 3)=\frac{2}{3}$ because the monkey does not know.


