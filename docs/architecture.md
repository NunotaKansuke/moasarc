# Architecture

An `Event` groups photometry by dataset and observer. A `MicrolensModel` describes the lens and its motion. moasarc computes the trajectory at each epoch and passes the geometry to the magnification engine. The engine derivatives propagate through the trajectory and photometric model. [Geometry conventions](ecosystem/geometry-bridge.md)

A `BayesModel` combines the likelihood with priors on physical parameters. It maps sampler coordinates to physical values and includes the log Jacobian in the compiled target. Source photometry can constrain the angular source radius, and a gapmoe provider can evaluate the Galactic prior at each draw. [Source-star models](research/source-star-model.md) · [Galactic prior](ecosystem/contract.md)

The same model supports posterior optimization, Fisher–Laplace approximation, Gaussian SVI and NumPyro NUTS. Given a candidate solution, the default NUTS initializer estimates local scales and correlations before warmup. [Inference examples and API](modeling.md#inference)
