"""
Evaluate the trained policies, print the final table and save the figures
"""

import argparse
import os
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from src.envs.ks1d import KSDynamics, get_actuators, get_batch_initial_conditions
from src.evaluation import compute_metrics, evaluate_policies, load_params, print_summary
from src.model import DecentralizedControlNet
from src.plots import plot_curves, plot_evolution, plot_initial_states, plot_per_seed

PARAMS_DIR = "results/params"
FIGURES_DIR = "results/figures"
SUMMARY_FILE = "resutls/summary.txt"

def main():
    """
    Read the settings, evaluate all the experiments and save the figures
    """

    parser = argparse.ArgumentParser(description='Evaluate the control policies')
    parser.add_argument('--config', default='configs/ks1d.yaml', help='YAML file with the settings')
    parser.add_argument('--experiment', help='Name of one experiment, all of them if not given')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    N, L, dt, seeds = cfg['N_fine'], cfg['L_domain'], cfg['dt'], cfg['seeds']
    model = DecentralizedControlNet(features=tuple(cfg['features']), L_domain=L, n_agents=cfg['n_agents'])
    dynamics = KSDynamics(policy_apply_fn=model.apply)
    xi_fixed = get_actuators(cfg['n_agents'], L)

    print("Creating test initial states ...")
    u0_batch = get_batch_initial_conditions(jax.random.PRNGKey(cfg['eval_seed']), cfg['eval_states'], N, L)

    experiments = [args.experiment] if args.experiment else list(cfg["experiments"])

    # Evaluate all seeds of each method
    energy_t, effort_t, metrics, train_times = {}, {}, {}, {}
    for name in experiments:
        print(f"Evaluating {name} ...")
        params_files = [f"{PARAMS_DIR}/{name}_seed{seed}.msgpack" for seed in seeds]
        energy_t[name], effort_t[name] = evaluate_policies(params_files, dynamics, u0_batch, xi_fixed, cfg)
        metrics[name] = compute_metrics(energy_t[name], effort_t[name])
        train_times[name] = np.loadtxt(f"{PARAMS_DIR}/{name}_times.txt")

    print(f"\nMean over {len(seeds)} seeds and {len(u0_batch)} initial states, N={N}")
    print_summary(metrics, train_times, SUMMARY_FILE)

    # Simulate one initial state without and with control, using mfpg policy if it was evaluated
    policy_name = "mfpg" if "mfpg" in experiments else experiments[0]
    zero_control_policy = lambda params, u, u_target, xi: jnp.zeros_like(xi)   # Dummy policy for zero control
    natural = KSDynamics(policy_apply_fn=zero_control_policy)
    params = load_params(f"{PARAMS_DIR}/{policy_name}_seed{seeds[0]}.msgpack")
    sim_args = (u0_batch[0], xi_fixed, jnp.zeros(N), params, cfg['eval_steps'], N, L, dt, cfg['sigma'])
    u_nat, _, _, _ = natural.unroll_controlled(*sim_args)
    u_ctrl, _, _, _ = dynamics.unroll_controlled(*sim_args)

    print()
    plot_initial_states(u0_batch[:3], L, f"{FIGURES_DIR}/initial_states.png")
    plot_evolution(u_nat, u_ctrl, L, dt, f"{policy_name}, seed {seeds[0]}", f"{FIGURES_DIR}/evolution.png")
    plot_curves(energy_t, effort_t, dt, f"{FIGURES_DIR}/curves.png")
    plot_per_seed(metrics, seeds, f"{FIGURES_DIR}/per_seed.png")

if __name__ == '__main__':
    main()