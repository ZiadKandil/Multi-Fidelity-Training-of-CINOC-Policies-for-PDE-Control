"""
Neural operator policy (DeepONet) for the decentralized control of a 1D periodic field
"""

from typing import Sequence
import jax
import jax.numpy as jnp
from flax import linen as nn

class DecentralizedControlNet(nn.Module):
    """
    Policy shared by all the actuators, each one sees only the field around it.
    Architecture (DeepONet), with features (64, 64):
    
        Branch: local error and its gradient (40) -> Dense 64 -> Dense 64
        Trunk: encoded position (8) -> Dense 32 -> Dense 32
        Head: branch and trunk joined (96) -> Dense 32 -> Dense 1

    Each dense layer is followed by tanh. The branch normalizes the values before tanh.
    The final output is multiplied by u_max.

    Attributes:
        features: Size of each layer of the branch network
        L_domain: Length of the domain
        u_max: Maximum control intensity
        n_agents: Number of actuators
    """

    features: Sequence[int]
    L_domain: float
    u_max: float = 1.0
    n_agents: int = 8

    def setup(self):
        """
        Define the frequencies used to encode the actuators positions
        """

        self.frequencies = jnp.array([1.0, 2.0, 4.0, 8.0])

    def branch_net(self, local_patch):
        """
        Encode what one actuator observes
        Args:
            local_patch: Local error and its gradient, shape (40,)
        Returns:
            The encoded observation, shape (features[-1],)
        """

        x = local_patch
        for feat in self.features:
            x = nn.Dense(feat)(x)
            x = x / (jnp.linalg.norm(x) + 1.0)  # Normalization
            x = nn.tanh(x)
        return x

    def trunk_net(self, xi_norm):
        """
        Encode the positions of the actuators
        Args:
            xi_norm: Positions divided by the domain length, shape (n_agents,)
        Returns:
            The encoded positions, shape (n_agents, 32)
        """

        angle = xi_norm[:, None] * self.frequencies * jnp.pi
        encoded = jnp.concatenate([jnp.sin(angle), jnp.cos(angle)], axis=-1)
        for feat in [32, 32]:
            encoded = nn.Dense(feat)(encoded)
            encoded = nn.tanh(encoded)
        return encoded

    @nn.compact   # to create layers directly then use them
    def __call__(self, u_curr, u_target, xi_fixed):
        """
        Compute the control intensity of each actuator
        Args:
            u_curr: Current state, shape (N,)
            u_target: Target state, shape (N,)
            xi_fixed: Actuators positions, shape (n_agents,)
        Returns:
            The control intensities between -u_max and u_max, shape (n_agents,)
        """

        xi_norm = xi_fixed / self.L_domain
        error = u_curr - u_target
        n_pde = u_curr.shape[0]
        dx = self.L_domain / n_pde
        error_grad = jnp.gradient(error) / dx

        # Observation length is half the distance between two actuators
        obs_length = self.L_domain / (2 * self.n_agents)
        window_size = int(round(obs_length / dx))  # Observation length in terms of grid points
        half_window = window_size // 2

        # Extend the error and its gradient by half a window because the domain is periodic
        padded_error = jnp.pad(error, (half_window, half_window), mode='wrap')
        padded_grad = jnp.pad(error_grad, (half_window, half_window), mode='wrap')

        def get_local_obs(xi_n):
            """
            Extract what one actuator observes
            Args:
                xi_n: Position of the actuator divided by domain length
            Returns:
                The local error and its gradient, 20 values each, shape (40,)
            """

            # get the location of the agent in grid points, add half window to account for padding
            center_idx = jax.lax.stop_gradient((xi_n * (n_pde - 1)).astype(int)) + half_window
            start = center_idx - half_window
            p_err = jax.lax.dynamic_slice(padded_error, (start,), (window_size,))
            p_grad = jax.lax.dynamic_slice(padded_grad, (start,), (window_size,))

            # Resize to 20 values, so the same network works on any grid
            p_err = jax.image.resize(p_err, (20,), method='bilinear')
            p_grad = jax.image.resize(p_grad, (20,), method='bilinear')

            return jnp.concatenate([p_err, p_grad])

        local_patches = jax.vmap(get_local_obs)(xi_norm)
        branch_out = jax.vmap(self.branch_net)(local_patches)  # shape (n_agents, 64)
        trunk_out = self.trunk_net(xi_norm)  # shape (n_agents, 32)
        combined = jnp.concatenate([branch_out, trunk_out], axis=-1)  # shape (n_agents, 96)

        x = nn.Dense(32)(combined)
        x = nn.tanh(x)
        u_raw = nn.Dense(1)(x).squeeze(-1)

        return self.u_max * jnp.tanh(u_raw)