"""
Evaluation of trained policies on test initial states
"""

from functools import partial
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from src.training import TRACK_WEIGHT, EFFORT_WEIGHT

def load_params(params_file):
    """
    Load the parameters of a trained policy
    Args:
        params_file: File saved by train_mf
    Returns:
        The parameters of the policy
    """

    with open(params_file, 'rb') as f:
        return flax.serialization.msgpack_restore(f.read())

@partial(jax.jit, static_argnames=('dynamics', 'eval_steps', 'L', 'dt', 'sigma'))
def simulate_policy(params, u_init, xi_fixed, dynamics, eval_steps, L, dt, sigma):
    """
    Simulate one policy from one initial state and measure it at every time step
    Args:
        params: Parameters of the policy
        u_init: Initial state, shape (N,)
        xi_fixed: Actuators positions, shape (n_agents,)
        dynamics: Simulator of the controlled system
        eval_steps: Number of time steps
        L: Length of the domain
        dt: Time step
        sigma: Width of the Gaussian influence of each actuator
    Returns:
        The energy and control effort over time, each of shape (eval_steps,)
    """

    u_target = jnp.zeros_like(u_init)
    u_traj, _, u_ctrl_traj, _ = dynamics.unroll_controlled(
        u_init, xi_fixed, u_target, params, eval_steps, u_init.shape[-1], L, dt=dt, sigma=sigma)
    return jnp.mean(u_traj**2, axis=1), jnp.mean(u_ctrl_traj**2, axis=1)  # Shape (eval_steps, N) --> (eval_steps,)

def evaluate_policies(params_files, dynamics, u0_batch, xi_fixed, cfg):
    """
    Evaluate the policies of one method, one policy for each seed
    Args:
        params_files: Files with the parameters, one for each seed
        dynamics: Simulator of the controlled system
        u0_batch: Test initial states, shape (eval_states, N)
        xi_fixed: Actuators positions, shape (n_agents,)
        cfg: Settings read from the YAML file
    Returns:
        The energy and control effort over time, averaged over the test initial states,
        each of shape (n_seeds, eval_steps) 
    """

    energy_t, effort_t = [], []           # Shapes will be (n_seeds, eval_steps)
    for params_file in params_files:
        params = load_params(params_file)
        energies, efforts = [], []       # Shapes will be (eval_states, eval_steps)
        for u0 in u0_batch:
            energy, effort = simulate_policy(params, u0, xi_fixed, dynamics,
                                             cfg['eval_steps'], cfg['L_domain'], cfg['dt'], cfg['sigma'])
            energies.append(np.array(energy))
            efforts.append(np.array(effort))
        # Average over the test initial states
        energy_t.append(np.mean(energies, axis=0))
        effort_t.append(np.mean(efforts, axis=0))
    return np.array(energy_t), np.array(effort_t)

def compute_metrics(energy_t, effort_t):
    """
    Summarize the curves of one method with one number for each seed
    Args:
        energy_t: Energy over time, shape (n_seeds, eval_steps)
        effort_t: Control effort over time, shape (n_seeds, eval_steps)
    Returns:
        A dictionary with the mean energy, the final energy, the mean effort and
        the cost, each of shape (n_seeds,)
    """

    energy = energy_t.mean(axis=1)
    effort = effort_t.mean(axis=1)
    return {
        'energy': energy,
        'final_energy': energy_t[:, -1],
        'effort': effort,
        'cost': TRACK_WEIGHT * energy + EFFORT_WEIGHT * effort,
    }

def print_summary(metrics, train_times, file, reference='mfpg'):
    """
    Print a table and compare the reference method with the others and save table in text file
    Args:
        metrics: Results of compute_metrics for each method
        train_times: Training times for each method, one for each seed
        file: Path of the text file
        reference: Method to compare with all the others
    """

    names = list(metrics)

    lines = [f"{'':16s}" + ''.join(f"{name:>14s}" for name in names)]

    for key in ['energy', 'final_energy', 'effort', 'cost']:
        lines.append(f"{key:16s}" + ''.join(f"{metrics[name][key].mean():>14.3e}" for name in names))

    lines.append(f"{'train time (s)':16s}" + ''.join(f"{np.mean(train_times[name]):>14.2f}" for name in names))

    lines.append("")

    # Count in how many seeds the reference method is better, if it was evaluated
    for name in names:
        if name == reference or reference not in metrics:
            continue
        counts = []
        for key in ['final_energy', 'effort']:
            better = np.sum(metrics[reference][key] < metrics[name][key])
            counts.append(f"{key} {better}/{len(metrics[name][key])}")
        lines.append(f"{reference} better than {name} (same seed): " + ', '.join(counts))

    # Print the table and save the text in the file
    text = "\n".join(lines)
    print(text)
    with open(file, "w") as f:
        f.write(text + "\n")
    print(f"\nTable saved in {file}")