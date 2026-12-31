"""
Training the policy on single fidelity or multi fidelity gradients
"""

import time
from functools import partial
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from tqdm.auto import tqdm, trange
from src.envs.ks1d import get_batch_initial_conditions, to_coarse

# Weights of the two parts of the loss
TRACK_WEIGHT = 10.0
EFFORT_WEIGHT = 0.001

def create_pools(cfg):
    """
    Create the initial states on both grids
    Args:
        cfg: Settings read from the yaml file
    Returns:
        The states on the fine grid, shape (pool_size, N_fine), and
        the same states on the coarse grid, shape (pool_size, N_coarse)
    """

    key = jax.random.PRNGKey(cfg['pool_seed'])
    key, pool_key = jax.random.split(key)
    pool_fine = get_batch_initial_conditions(pool_key, cfg['pool_size'], cfg['N_fine'], cfg['L_domain'])
    pool_coarse = to_coarse(pool_fine, cfg['N_coarse'])
    return pool_fine, pool_coarse

def create_optimizer(learning_rate):
    """
    Create the Adam optimizer with gradient clipping
    Args:
        learning_rate: Initial learning rate, it is halved every 500 updates
    Returns:
        The optax optimizer
    """

    lr_schedule = optax.exponential_decay(learning_rate, 500, 0.5)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_schedule))

def loss_fn(params, u_init, xi_fixed, u_target, dynamics, T_steps, L, dt, sigma):
    """
    Simulate one trajectory and compute its loss
    Args:
        params: Parameters of the policy
        u_init: Initial state, shape (N,)
        xi_fixed: Actuators positions, shape (n_agents,)
        u_target: Target state, shape (N,)
        dynamics: Simulator of the controlled system
        T_steps: Number of time steps
        L: Length of the domain
        dt: Time step
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The total loss and a tuple of its two parts (tracking, effort)
    """

    u_traj, _, u_ctrl_traj, _ = dynamics.unroll_controlled(
        u_init, xi_fixed, u_target, params, T_steps, u_init.shape[-1], L, dt=dt, sigma=sigma
    )
    l_track = jnp.mean((u_traj - u_target[None, :])**2)
    l_effort = jnp.mean(u_ctrl_traj**2)
    total_loss = TRACK_WEIGHT * l_track + EFFORT_WEIGHT * l_effort
    return total_loss, (l_track, l_effort)

@partial(jax.jit, static_argnames=('dynamics', 'optimizer', 'T_steps', 'L', 'dt', 'sigma'))
def train_step(params, opt_state, u_init_batch, xi_fixed_batch, u_target_batch,
               dynamics, optimizer, T_steps, L, dt, sigma):
    """
    Update the parameters once with the mean gradient of the batch (single fidelity)
    Args:
        params: Policy parameters
        opt_state: State of the optimizer
        u_init_batch: Initial states, shape (batch, N)
        xi_fixed_batch: Actuators positions, shape (batch, n_agents)
        u_target_batch: Target states, shape (batch, N)
        dynamics: Simulator of the controlled system
        optimizer: The optax optimizer
        T_steps: Number of time steps
        L: Length of the domain
        dt: Time step
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The new parameters, the new optimizer state, the mean loss and its two parts
    """

    batched_loss_fn = jax.vmap(loss_fn, in_axes=(None, 0, 0, 0, None, None, None, None, None))

    def mean_loss_fn(p):
        """
        Compute mean loss of the batch
        Args:
            p: Parameters of the policy
        Returns:
            The mean loss and its two parts
        """

        losses, auxs = batched_loss_fn(p, u_init_batch, xi_fixed_batch,
                                       u_target_batch, dynamics, T_steps, L, dt, sigma)
        return jnp.mean(losses), jax.tree_util.tree_map(jnp.mean, auxs)

    (loss, aux), grads = jax.value_and_grad(mean_loss_fn, has_aux=True)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss, aux

@partial(jax.jit, static_argnames=('dynamics', 'T_steps', 'L', 'dt', 'sigma'))
def grads_per_sample(params, u_init_batch, xi_fixed_batch, u_target_batch,
               dynamics, T_steps, L, dt, sigma):
    """
    Compute one gradient for each initial state without averaging them
    Args:
        params: Policy parameters
        u_init_batch: Initial states, shape (batch, N)
        xi_fixed_batch: Actuators positions, shape (batch, n_agents)
        u_target_batch: Target states, shape (batch, N)
        dynamics: Simulator of the controlled system
        T_steps: Number of time steps
        L: Length of the domain
        dt: Time step
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The mean loss, its two parts and the gradients, shape (batch, n_params)
    """

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    batched_grad_fn = jax.vmap(grad_fn, in_axes=(None, 0, 0, 0, None, None, None, None, None))
    (losses, auxs), grads = batched_grad_fn(params, u_init_batch, xi_fixed_batch, u_target_batch,
                                           dynamics, T_steps, L, dt, sigma)
    # Put all the parameters of each gradient in one long vector
    G = jax.vmap(lambda g: ravel_pytree(g)[0])(grads)
    return jnp.mean(losses), jax.tree_util.tree_map(jnp.mean, auxs), G

@jax.jit
def cv_stats(G_h, G_l):
    """
    Compare the high and low fidelity gradients of the same initial states
    Args:
        G_h: High fidelity gradients, shape (N_h, n_params)
        G_l: Low fidelity gradients, shape (N_h + N_l, n_params), the first N_h
        use the same initial states as G_h
    Returns:
        The covariance, the high fidelity variance and low fidelity variance
    """

    N_h = G_h.shape[0]
    dh = G_h - G_h.mean(axis=0)
    dl = G_l[:N_h] - G_l[:N_h].mean(axis=0)
    cov = jnp.sum(dh * dl)
    var_h = jnp.sum(dh**2)
    var_l = jnp.sum(dl**2)
    return cov, var_h, var_l

@jax.jit
def cv_grad(G_h, G_l, c):
    """
    Correct the high fidelity gradients with the control variate
    Args:
        G_h: High fidelity gradients, shape (N_h, n_params)
        G_l: Low fidelity gradients, shape (N_h + N_l, n_params)
        c: Control variate coefficient
    Returns:
        The mean corrected gradient, shape (n_params,) and the variance of
        the corrected gradient
    """

    N_h = G_h.shape[0]
    Z = G_h + c * (G_l[:N_h] - G_l.mean(axis=0))
    var_z = jnp.sum((Z - Z.mean(axis=0))**2)
    return Z.mean(axis=0), var_z

@partial(jax.jit, static_argnames=('optimizer'))
def apply_grads(params, opt_state, grads, optimizer):
    """
    Update the parameters once with a given gradient
    Args:
        params: Parameters of the policy
        opt_state: State of the optimizer
        grads: Gradient, with the same structure as params
        optimizer: The optax optimizer
    Returns:
        The new parameters and new optimizer state
    """

    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state

def train_mf(cfg, model, dynamics, optimizer, xi_fixed, pool_fine, pool_coarse,
                name, params_file, seed, use_cv, batch, coarse):
    """
    Train one policy and save its parameters
    Args:
        cfg: Settings read from YAML file
        model: Policy network
        dynamics: Simulator of the controlled system
        optimizer: Optax optimizer
        xi_fixed: Actuators positions, shape (n_agents,)
        pool_fine: Initial states on the fine grid, shape (pool_size, N_fine)
        pool_coarse: Initial states on the coarse grid, shape (pool_size, N_coarse)
        name: Name of the experiment for the printed messages
        params_file: File where the parameters are saved
        seed: Random seed
        use_cv: If True, use the multi fidelity control variate
        batch: Number of initial states per update
        coarse: If True, train only on the coarse grid
    Returns:
        The trained parameters and training time in seconds 
    """

    N_l = cfg['N_l']       # Extra coarse simulations
    eta_ma = cfg['eta_ma']   # Running average coefficient
    sim = dict(dynamics=dynamics, T_steps=cfg['T_steps'], L=cfg['L_domain'],
               dt=cfg['dt'], sigma=cfg['sigma'])  # Shortcut for some functions calls
    pool_size = pool_fine.shape[0]
    u_init_pool = pool_coarse if coarse else pool_fine
    xi_fixed_batch = jnp.tile(xi_fixed, (batch, 1))    # shape (n_agents,) -> (batch, n_agents)
    xi_fixed_l = jnp.tile(xi_fixed, (batch + N_l, 1))  # shape (n_agents,) -> (batch + N_l, n_agents)
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    dummy_u = jnp.zeros_like(pool_coarse[0])  # Dummy field to initialize the model
    params = model.init(init_key, dummy_u, dummy_u, xi_fixed)
    opt_state = optimizer.init(params)
    _, unravel = ravel_pytree(params)  # To get a function opposite to ravel_pytree
    rho_ema = np.nan                   # Moving average of the correlation

    print(f"Starting training ({name}, seed {seed}) ...")
    start_time = time.time()

    for epoch in trange(cfg['epochs']):

        key, subkey, subkey_l = jax.random.split(key, 3)
        idx = jax.random.randint(subkey, (batch,), 0, pool_size)  # To pick random initial states from the pool
        u_init_b = u_init_pool[idx]
        u_target_b = jnp.zeros_like(u_init_b)

        if use_cv:
            loss, aux, G_h = grads_per_sample(params, u_init_b, xi_fixed_batch, u_target_b, **sim)
            # Low fidelity, same initial states plus N_l other ones
            idx_l = jax.random.randint(subkey_l, (N_l,), 0, pool_size)
            u_init_l = jnp.concatenate([pool_coarse[idx], pool_coarse[idx_l]], axis=0)
            _, _, G_l = grads_per_sample(params, u_init_l, xi_fixed_l, jnp.zeros_like(u_init_l), **sim)

            # Moving averages of the correlation and standard deviations
            cov, var_h, var_l = (float(v) for v in cv_stats(G_h, G_l))
            if var_h > 0 and var_l > 0:
                rho, std_h, std_l = cov / np.sqrt(var_h * var_l) , np.sqrt(var_h), np.sqrt(var_l)
                if np.isnan(rho_ema):     # Account for first measurement
                    rho_ema, std_h_ema, std_l_ema = rho, std_h, std_l
                else:
                    rho_ema = eta_ma * rho_ema + (1 - eta_ma) * rho
                    std_h_ema = eta_ma * std_h_ema + (1 - eta_ma) * std_h
                    std_l_ema = eta_ma * std_l_ema + (1 - eta_ma) * std_l

            c = -rho_ema * std_h_ema / std_l_ema if rho_ema > 0 else 0.0
            grads, var_z = cv_grad(G_h, G_l, c)
            params, opt_state = apply_grads(params, opt_state, unravel(grads), optimizer)
        else:
            params, opt_state, loss, aux = train_step(params, opt_state, u_init_b, xi_fixed_batch,
                                           u_target_b, optimizer=optimizer, **sim)

        if epoch % 10 == 0:
            msg = f"Epoch {epoch:03d} | Loss: {loss:.4f} | Track: {aux[0]:.4f} | Effort: {aux[1]:.4f}"
            if use_cv:
                var_ratio = float(var_z) / var_h if var_h > 0 else np.nan
                msg += f" | rho: {rho_ema:.3f} | c: {c:.3f} | var ratio: {var_ratio:.3f}"
            tqdm.write(msg)

    jax.block_until_ready(params)  # Wait until training finishes to calculate training time
    train_time = time.time() - start_time
    print(f"Training {name}, seed {seed} finished in {train_time:.2f}s")

    with open(params_file, 'wb') as f:
        f.write(flax.serialization.to_bytes(params))

    print(f"Parameters saved in {params_file}")
    return params, train_time