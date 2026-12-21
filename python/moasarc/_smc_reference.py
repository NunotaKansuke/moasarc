"""Normalized reference distributions fitted to the branch pilot draws."""

import numpy as np


def fit_reference(draws, inverse_mass, key, *, num_steps):
    import jax
    import jax.numpy as jnp
    from jax.example_libraries.stax import Tanh
    from numpyro.distributions import MultivariateStudentT, TransformedDistribution
    from numpyro.distributions.flows import InverseAutoregressiveTransform
    from numpyro.distributions.transforms import LowerCholeskyAffine
    from numpyro.nn import AutoregressiveNN
    from numpyro.optim import Adam

    centre = draws.mean(axis=0)
    lower = np.linalg.cholesky(inverse_mass)
    dimension = len(centre)
    degrees_of_freedom = 12.0
    scale = np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
    white = np.linalg.solve(lower, (draws - centre).T).T
    holdout = max(1, len(white) // 4)
    train = jnp.asarray(white[:-holdout])
    validation = jnp.asarray(white[-holdout:])
    base = MultivariateStudentT(degrees_of_freedom, jnp.zeros(dimension), scale * jnp.eye(dimension))
    # A Student-t base gives the invertible flow its heavy tails.
    permutations = (jnp.arange(dimension), jnp.arange(dimension - 1, -1, -1))
    networks = [
        AutoregressiveNN(dimension, [max(8, 2 * dimension)], permutation=order, nonlinearity=Tanh)
        for order in permutations
    ]
    parameters = []
    for (init, _), subkey in zip(networks, jax.random.split(key, len(networks))):
        _, init_parameters = init(subkey, (-1, dimension))
        # Begin at the identity by zeroing the final masked affine layer.
        zeros = jax.tree_util.tree_map(jnp.zeros_like, init_parameters[-1])
        parameters.append((*init_parameters[:-1], zeros))
    parameters = tuple(parameters)

    def flow(params):
        transforms = []
        for (_, apply), layer_params in zip(networks, params):
            def autoregressive(x, apply=apply, layer_params=layer_params):
                mean, log_scale = apply(layer_params, x)
                return mean, 2.0 * jnp.tanh(log_scale)

            # Use the inverse as the generative transform. Scoring a fixed
            # sampler position then requires a single pass through each MADE.
            transforms.append(InverseAutoregressiveTransform(autoregressive).inv)
        return TransformedDistribution(base, transforms)

    def negative_log_density(params, rows):
        return -flow(params).log_prob(rows).mean()

    optimizer = Adam(3e-3)

    @jax.jit
    def fit(initial):
        def step(_, carry):
            state, best, best_loss = carry
            _, state = optimizer.eval_and_update(lambda p: (negative_log_density(p, train), ()), state)
            current = optimizer.get_params(state)
            loss = negative_log_density(current, validation)
            improved = jnp.isfinite(loss) & (loss < best_loss)
            best = jax.tree_util.tree_map(lambda a, b: jnp.where(improved, a, b), current, best)
            return state, best, jnp.where(improved, loss, best_loss)

        state = optimizer.init(initial)
        initial_loss = negative_log_density(initial, validation)
        _, best, loss = jax.lax.fori_loop(0, num_steps, step, (state, initial, initial_loss))
        return best, loss

    best, loss = fit(parameters)
    diagnostics = {
        "kind": "flow",
        "base_df": degrees_of_freedom,
        "holdout_size": holdout,
        "reference_holdout_nll": float(loss),
    }
    return TransformedDistribution(flow(best), LowerCholeskyAffine(centre, lower)), diagnostics
