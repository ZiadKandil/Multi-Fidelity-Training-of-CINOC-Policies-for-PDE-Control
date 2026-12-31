"""
Train the policies of one or more experiments and save their parameters
"""

import argparse
import os
import numpy as np
import yaml
from src.envs.ks1d import KSDynamics, get_actuators
from src.model import DecentralizedControlNet
from src.training import create_optimizer, create_pools, train_mf

PARAMS_DIR = "results/params"

def main():
    """
    Read the settings and train one policy for each experiment and seed
    """

    parser = argparse.ArgumentParser(description='Train the control policies')
    parser.add_argument('--config', default='configs/ks1d.yaml', help='YAML file with the settings')
    parser.add_argument('--experiment', help='Name of one experiment, all of them if not given')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(PARAMS_DIR, exist_ok=True)

    model = DecentralizedControlNet(features=tuple(cfg['features']), L_domain = cfg['L_domain'], 
                                    n_agents=cfg['n_agents'])
    dynamics = KSDynamics(policy_apply_fn=model.apply)
    optimizer = create_optimizer(cfg['learning_rate'])
    xi_fixed = get_actuators(cfg['n_agents'], cfg['L_domain'])

    print('Creating initial states ...')
    pool_fine, pool_coarse = create_pools(cfg)

    # If experiment is not given, run all experiments
    experiments = [args.experiment] if args.experiment else list(cfg['experiments'])

    for name in experiments:
        train_times = []
        for seed in cfg['seeds']:
            params_file = f'{PARAMS_DIR}/{name}_seed{seed}.msgpack'
            _, train_time = train_mf(
                cfg, model, dynamics, optimizer, xi_fixed, pool_fine, pool_coarse,
                name, params_file, seed, **cfg['experiments'][name]
            )
            train_times.append(train_time)

        # Save training time for each seed in a txt file
        np.savetxt(f'{PARAMS_DIR}/{name}_times.txt', train_times, fmt='%.2f')

if __name__ == '__main__':
    main()