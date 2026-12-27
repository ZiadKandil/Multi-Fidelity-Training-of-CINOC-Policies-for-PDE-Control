"""
1D Kuramoto-Sivashinsky equation with fixed actuators on a periodic domain
"""

from functools import partial
import jax
import jax.numpy as jnp

def get_actuators(n_agents, L):
    """
    place the actuators evenly across the domain
    Args:
        n_agents: Number of actuators
        L: Domain length
    Returns:
        The actuators positions, shape (n_agents,)
    """

    positions = jnp.linspace(0, L, n_agents, endpoint=False)
    # Adding half spacing to move each actuator to the middle of its section
    positions +=  (L / n_agents) / 2 
    return positions

def forcing_fn(xi_fixed, u_intensities, N, L, sigma):
    """
    Compute the total Gaussian forcing of the actuators
    Args:
        xi_fixed: Actuators positions, shape (n_agents,)
        u_intensities: Control intensity of each actuator, shape (n_agents,)
        N: Number of grid points
        L: Domain length
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The forcing at every grid point, shape (N,)
    """

    x_coords = jnp.linspace(0, L, N, endpoint=False)

    def single_actuator(pos, intensity):
        """
        Compute the forcing of one actuator
        Args:
            pos: Position of the actuator
            intensity: Control intensity of the actuator
        Returns:
            The forcing at every grid point, shape (N,)
        """

        # Compute the distance between each grid point and the actuator considering that the domain is periodic
        dist = jnp.abs(x_coords - pos)
        dist = jnp.minimum(dist, L - dist)
        return intensity * jnp.exp(-(dist**2) / (2 * sigma**2))

    forcings = jax.vmap(single_actuator)(xi_fixed, u_intensities) # Shape (n_agents, N)
    return jnp.sum(forcings, axis=0) # Sum across actuators, shape (N,)

def ks_spectral_step(u_hat, u_field, xi_fixed, u_control, k, L_linear, N, L, dt, sigma):
    """
    Advance the KS equation by one time step.
    The linear terms use the Crank-Nicolson scheme. The non linear term and forcing are explicit.
    KS equation, with state u and forcing f:
        u_t + u * u_x + u_xx + u_xxxx = f
    Keep the time derivative on the left, with u * u_x = 1/2 * (u^2)_x:
        u_t = -u_xx - u_xxxx - 1/2 * (u^2)_x + f
    Fourier space, each x derivative is a multiplication by i*k:
        u_hat_t = -(i*k)^2 * u_hat - (i*k)^4 * u_hat - 1/2 * i*k * FFT(u^2) + f_hat
    
    Args:
        u_hat: Fourier coefficients of the state, shape (N // 2 + 1,)
        u_field: State in real space, shape (N,)
        xi_fixed: Actuator positions, shape (n_agents,)
        u_control: Control intensity of each actuator, shape (n_agents,)
        k: Wavenumbers, shape (N // 2 + 1)
        L_linear: Linear operator in Fourier space, K^2 - k^4
        N: Number of grid points
        L: Length of the domain
        dt: Time step
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The next state as a tuple (Fourier coefficients, real space field)
    """

    u_sq = u_field**2
    u_sq_hat = jnp.fft.rfft(u_sq)
    nonlinear_term_hat = -0.5 * (1j * k) * u_sq_hat
    f_field = forcing_fn(xi_fixed, u_control, N, L, sigma)
    f_hat = jnp.fft.rfft(f_field)

    # (u_hat_next - u_hat) / dt = L_linear * (u_hat_next + u_hat) / 2 + nonlinear_term_hat + f_hat

    denom = 1.0 - (dt / 2.0) * L_linear
    numer = (1.0 + (dt / 2.0) * L_linear) * u_hat + dt * (nonlinear_term_hat + f_hat)

    u_hat_next = numer / denom
    u_next = jnp.fft.irfft(u_hat_next)

    return u_hat_next, u_next

def generate_random_noise(key, N_grid, L, scale=0.01):
    """
    Generate random noise with zero mean
    Args:
        key: Jax random key
        N_grid: Number of grid points
        L: Length of the domain
        scale: Standard deviation of the noise
    Returns:
        The noise field, shape (N_grid,)
    """

    u = jax.random.normal(key, shape = (N_grid,)) * scale
    u = u - jnp.mean(u)
    return u

@partial(jax.jit, static_argnames=('N_grid', 'L', 'warmup_time', 'dt'))
def evolve_to_attractor(key, N_grid, L, warmup_time=1000.0, dt=0.05):
    """
    Evolve random noise without control until it reaches the chaotic attractor.
    Args:
        key: Jax random key
        N_grid: Number of grid points
        L: Length of the domain
        warmup_time: Simulated time of the warm up
        dt: Time step
    Returns:
        A chaotic state, shape (N_grid,)
    """

    u_init = generate_random_noise(key, N_grid, L)
    u_hat = jnp.fft.rfft(u_init)
    dx = L / N_grid
    k = 2 * jnp.pi * jnp.fft.rfftfreq(N_grid, d=dx)   # Wave number
    L_linear = k**2 - k**4  # Linear operator in Fourier space
    steps = int(warmup_time / dt)
    # Dummy actuators positions and intensities for uncontolled initial field
    xi_dummy = jnp.zeros(1)
    u_control_dummy = jnp.zeros(1)

    def warmup_step(carry, _):
        """
        Advance the uncontrolled system by 1 time step
        Args:
            carry: Current state as (Fourier coefficients, real space field)
            _: Unused input required by jax.lax.scan
        Returns:
            A tuple with the next state and None, because no history is saved during warmup
        """

        u_hat_curr, u_curr = carry
        u_hat_next, u_next = ks_spectral_step(
            u_hat_curr, u_curr, xi_dummy, u_control_dummy,
            k=k, L_linear=L_linear, N=N_grid, L=L, dt=dt, sigma=1.0
        )
        return (u_hat_next, u_next), None

    (u_hat_final, u_final), _ = jax.lax.scan(
        warmup_step,
        (u_hat, u_init),
        None,
        length=steps
    )
    return u_final

def get_batch_initial_conditions(key, batch_size, N_grid, L):
    """
    Generate a batch of independent chaotic states
    Args:
        key: Jax random key
        batch_size: Number of states
        N_grid: Number of grid points
        L: Length of domain
    Returns:
        The chaotic states, shape (batch_size, N_grid) 
    """

    keys = jax.random.split(key, batch_size)
    batch_u = jax.vmap(evolve_to_attractor, in_axes=(0, None, None))(keys, N_grid, L)
    return batch_u

def to_coarse(u, N_c):
    """
    Move fields to a coarser grid by keeping only the lowest Fourier modes.
    Args:
        u: Fields on the fine grid, shape (..., N)
        N_c: Number of grid points on coarse grid
    Returns:
        The fields on the coarse grid, shape (..., N_c)
    """

    u_hat = jnp.fft.rfft(u, axis=-1)[..., :N_c // 2 + 1]
    return jnp.fft.irfft(u_hat, n=N_c, axis=-1) * (N_c / u.shape[-1])

class KSDynamics:
    """
    Simulation of the KS equation in closed loop with a policy.
    """

    def __init__(self, policy_apply_fn):
        self.policy_apply_fn = policy_apply_fn

    def unroll_controlled(
            self, u_init, xi_fixed, u_target, params, t_steps,
            N_grid, L, dt, sigma
    ):
        """
        Simulate the controlled system for t_steps time steps
        Args:
            u_init: Initial state, shape (N_grid,)
            xi_fixed: Actuators positions, shape (n_agents,)
            u_target: Target state, shape (N_grid,)
            params: Parameters of the policy
            t_steps: Number of time steps
            N_grid: Number of grid points
            L: Length of the domain
            dt: Time step
            sigma: Width of the Gaussian influence of each actuator
        Returns:
            A tuple with the states (t_steps, N_grid), and the positions, control
            intensities and velocities of the actuators, each of shape (t_steps, n_agents).
            Velocities are zero because the actuators are fixed.
        """

        dx = L / N_grid
        k = 2 * jnp.pi * jnp.fft.rfftfreq(N_grid, d=dx)
        L_linear = k**2 - k**4
        u_hat_init = jnp.fft.rfft(u_init)

        def step_fn(carry, _):
            """
            Apply the policy and advance the system by one time step.
            Args:
                carry: Current state as (Fourier coefficients, real space fields)
                _: Unused input required by jax.lax.scan
            Returns:
                A tuple with the next state and the values saved at this step:
                state, actuator positions, control intensities and velocities
            """
            
            u_hat_curr, u_curr = carry
            u_control = self.policy_apply_fn(params, u_curr, u_target, xi_fixed)
            u_hat_next, u_next = ks_spectral_step(
                u_hat_curr, u_curr, xi_fixed, u_control,
                k, L_linear, N=N_grid, L=L, dt=dt, sigma=sigma
            )
            v_dummy = jnp.zeros_like(u_control)  # dummy velocity
            return (u_hat_next, u_next), (u_next, xi_fixed, u_control, v_dummy)

        _, trajectory = jax.lax.scan(
            step_fn,
            (u_hat_init, u_init),
            None,
            length=t_steps
        )
        return trajectory