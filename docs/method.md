# Method Overview

AG-RaNN is a residual-driven randomized neural-network framework. Hidden-layer
parameters remain fixed after construction, while output coefficients are
computed by linear least squares for linear residuals or at each linearized
Picard or Newton step for the nonlinear PDEs studied here.

## Frequency-based initialization

The initial random-feature scale is selected by comparing residual frequency
content with candidate basis functions. This replaces a manually tuned random
range with a constructive, problem-informed choice.

## Neuron growth

The current residual is evaluated at collocation points. New neurons are placed
using high-residual locations and residual frequency information, increasing
width while retaining a linear output solve.

## Layer growth

When width alone is insufficient, localized basis functions are constructed
from residual indicators and added as a new hidden layer. The implementation
keeps the paper's original feature formulas and update order.

## Domain splitting

For discontinuous or piecewise-smooth solutions, the approximation range is
used to split the domain. Separate randomized subnetworks then specialize on
the resulting subdomains.

## PDE benchmarks

1. Poisson in one to three dimensions, including two peaks and a narrow ridge.
2. Polyharmonic equations of orders 2, 4, 8, 12 and 16.
3. Advection–reaction with nine discontinuities.
4. Burgers equations with smooth, rarefaction and shock solutions.
5. Allen–Cahn with 100 seeds and pointwise ensemble averaging.
