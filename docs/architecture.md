# Architecture

An `Event` groups photometry by dataset and observer. A `MicrolensModel` describes the lens and its motion. moasarc computes the trajectory at each epoch and passes the geometry to the magnification engine. The engine derivatives propagate through the trajectory and photometric model. [Geometry conventions](ecosystem/geometry-bridge.md)

[`Model`](model-api.md) combines a `System` with `Photometry`, optional Galactic information, other observations and priors. It resolves the dependencies into one `BayesModel`. The compiled target maps sampler coordinates to physical values and includes the log Jacobian. [Source-star models](research/source-star-model.md) · [Galactic prior](ecosystem/contract.md)

Optimization, Fisher–Laplace approximation, Gaussian SVI, NumPyro NUTS and tempered SMC share this definition. A `Project` records each fit, including its inputs, settings, samples and diagnostics. [Inference examples and API](modeling.md#inference)
