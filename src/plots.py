"""
Figures of the initial states, controlled system and comparison between different methods
"""

import matplotlib.pyplot as plt
import numpy as np
from src.training import TRACK_WEIGHT, EFFORT_WEIGHT

# Shape of the points for each method
MARKERS = ['d', 'o', 's', '^', 'v', 'P']

def save_figure(fig, file):
    """
    Save a figure and close it
    Args:
        fig: Matplotlib figure
        file: File where the figure is saved
    """

    fig.savefig(file, dpi=150)
    plt.close(fig)
    print(f"Figure saved in {file}")

def plot_initial_states(u_samples, L, file):
    """
    Plot some chaotic initial states
    Args:
        u_samples: Initial states, shape (n_samples, N)
        L: Length of the domain
        file: File where the figure is saved 
    """

    x = np.linspace(0, L, u_samples.shape[1], endpoint=False)
    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    for i, u in enumerate(u_samples):
        ax.plot(x, u, label=f"Sample {i + 1}")
    ax.set_title(f"Chaotic initial states (L={L})")
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"State $u(x)$")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, file)

def plot_evolution(u_nat, u_ctrl, L, dt, name, file):
    """
    Compare the system without control and with control policy from the same initial state
    Args:
        u_nat: States without control, shape (eval_steps, N)
        u_ctrl: States with control policy, shape (eval_steps, N)
        L: Length of the domain
        dt: Time step
        name: Name of the policy for the title
        file: File where the figure is saved
    """

    u_nat, u_ctrl = np.array(u_nat), np.array(u_ctrl)
    t = np.arange(len(u_nat)) * dt
    vmax = 2.5 * u_nat.std()       # To have same color limits

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    for ax, u, title in zip(axes, [u_nat, u_ctrl], ["Without control", f"With control ({name})"]):
        im = ax.imshow(u.T, aspect='auto', origin='lower', cmap='RdBu_r',
                       extent=[t[0], t[-1], 0, L], vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.set_ylabel(r"Position $x$")
    fig.colorbar(im, ax=axes[:2], label=r"State $u(x,t)$")

    axes[2].plot(t, np.mean(u_nat**2, axis=1), color='grey', ls='--', lw=2, label='Without control')
    axes[2].plot(t, np.mean(u_ctrl**2, axis=1), color='navy', lw=2, label='With control')
    axes[2].set_yscale("log")
    axes[2].set_title("Energy over time")
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel(r"Energy $\langle u^2 \rangle$")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    save_figure(fig, file)

def plot_curves(energy_t, effort_t, dt, file):
    """
    Plot the energy, effort and cost over time averaged over the seeds
    Args:
        energy_t: Energy over time of each method, shape (n_seeds, eval_steps)
        effort_t: Effort over time of each method, shape (n_seeds, eval_steps)
        dt: Time step
        file: File where figure is saved
    """

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    for name in energy_t:
        energy = energy_t[name].mean(axis=0)
        effort = effort_t[name].mean(axis=0)
        cost = TRACK_WEIGHT * energy + EFFORT_WEIGHT * effort
        t = np.arange(len(energy)) * dt
        for ax, curve in zip(axes, [energy, effort, cost]):
            ax.plot(t, curve, lw=2, label=name)

    for ax, title in zip(axes, [r"Energy $\langle u^2 \rangle$", r"Effort $\langle u_c^2 \rangle$", "Cost"]):
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_xlabel("Time")
        ax.legend()
        ax.grid(alpha=0.3)
    save_figure(fig, file)

def plot_per_seed(metrics, seeds, file):
    """
    Plot the final energy and effort of each seed, dashed lines are the means
    Args:
        metrics: Result of compute_metrics for each method
        seeds: Random seeds used for training
        file: File where figure is saved
    """

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout='constrained')
    x = np.arange(len(seeds))
    for ax, key, title in zip(axes, ['final_energy', 'effort'], ['Final energy', 'Effort']):
        for i, name in enumerate(metrics):
            values = metrics[name][key]
            ax.plot(x, values, marker=MARKERS[i], color=f"C{i}", label=name)
            ax.axhline(values.mean(), color=f"C{i}", ls='--', alpha=0.6)
        ax.set_title(f"{title} per seed (dashed = mean)")
        ax.set_yscale("log")
        ax.set_xticks(x, seeds)
        ax.set_xlabel("Seed")
        ax.grid(alpha=0.3)

    # One legend for both plots
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))
    save_figure(fig, file)