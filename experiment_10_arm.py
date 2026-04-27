import numpy as np
import matplotlib.pyplot as plt
import multiprocessing as mp
from functools import partial
from environment import RottingBanditEnv, RottingArm
from fewa import FEWA, EffFEWA
from baselines import UCB1, SW_UCB, D_UCB, wSWA

def run_experiment(env, algo, horizon):
    env.reset()
    rewards = np.zeros(horizon)
    actions = np.zeros(horizon, dtype=int)
    for t in range(horizon):
        action = algo.select_arm()
        reward = env.step(action)
        algo.update(action, reward)
        rewards[t] = reward
        actions[t] = action
    return rewards, actions

def arm1_decay(n):
    return 0.0

class ArmDecay:
    def __init__(self, delta):
        self.delta = delta
    def __call__(self, n):
        return 2 * self.delta if n >= 1000 else 0.0

def create_10_arm_env():
    arms = []
    arms.append(RottingArm(initial_mean=0.0, decay_function=arm1_decay, noise_std=1.0))
    deltas = np.geomspace(0.001, 10.0, num=9)
    for delta in deltas:
        arms.append(RottingArm(initial_mean=delta, decay_function=ArmDecay(delta), noise_std=1.0))
    return RottingBanditEnv(arms), deltas

def run_single_trial(trial_idx, horizon):
    np.random.seed(trial_idx)
    
    env, _ = create_10_arm_env()
    oracle_expected_rewards = env.simulate_oracle(horizon)
    oracle_cumulative = np.cumsum(oracle_expected_rewards)
    
    algo_instances = {
        'EFF-FEWA': EffFEWA(n_arms=10, sigma=1.0),
        'UCB1': UCB1(n_arms=10, sigma=1.0),
        'SW-UCB': SW_UCB(n_arms=10, window_size=1000, sigma=1.0),
        'D-UCB': D_UCB(n_arms=10, gamma=0.99, sigma=1.0),
        'wSWA': wSWA(n_arms=10, alpha=0.2)
    }
    
    trial_regrets = {}
    trial_regrets_per_arm = {}
    
    for name, algo in algo_instances.items():
        rewards, actions = run_experiment(env, algo, horizon)
        trial_regrets[name] = oracle_cumulative - np.cumsum(rewards)
        
        per_arm = np.zeros(10)
        for t in range(horizon):
            per_arm[actions[t]] += (oracle_expected_rewards[t] - rewards[t])
        trial_regrets_per_arm[name] = per_arm
        
    return trial_regrets, trial_regrets_per_arm

def main():
    np.random.seed(42)
    horizon = 25000
    n_trials = 500  # Publication quality
    
    print(f"Simulating 10-arm setting across {n_trials} trials...")
    
    pool = mp.Pool(mp.cpu_count())
    func = partial(run_single_trial, horizon=horizon)
    results = pool.map(func, range(n_trials))
    pool.close()
    pool.join()
    
    algos = ['EFF-FEWA', 'UCB1', 'SW-UCB', 'D-UCB', 'wSWA']
    regrets = {algo: np.zeros((n_trials, horizon)) for algo in algos}
    regrets_per_arm = {algo: np.zeros((n_trials, 10)) for algo in algos}
    
    for i, (tr, tpa) in enumerate(results):
        for name in algos:
            regrets[name][i] = tr[name]
            regrets_per_arm[name][i] = tpa[name]
            
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Subplot 1: Cumulative Regret
    colors = {'EFF-FEWA': 'green', 'UCB1': 'red', 'SW-UCB': 'purple', 'D-UCB': 'orange', 'wSWA': 'brown'}
    linestyles = {'EFF-FEWA': '--', 'UCB1': '-', 'SW-UCB': '-', 'D-UCB': '-', 'wSWA': '-'}
    
    for name in algos:
        avg_regret = np.mean(regrets[name], axis=0)
        std_regret = np.std(regrets[name], axis=0) / np.sqrt(n_trials)
        axes[0].plot(avg_regret, label=name, color=colors[name], linestyle=linestyles[name])
        axes[0].fill_between(range(horizon), avg_regret - std_regret, avg_regret + std_regret, color=colors[name], alpha=0.2)
        
    axes[0].set_title("Cumulative Regret in 10-arm Rotting Bandits")
    axes[0].set_xlabel("Time Step (t)")
    axes[0].set_ylabel("Cumulative Regret")
    axes[0].legend()
    axes[0].grid(True)
    
    # Subplot 2: Regret per arm at the end
    width = 0.15
    x = np.arange(10)
    for i, name in enumerate(algos):
        avg_per_arm = np.mean(regrets_per_arm[name], axis=0)
        axes[1].bar(x + i*width, avg_per_arm, width, label=name, color=colors[name])
        
    axes[1].set_title("Regret Per Arm at T=25000")
    axes[1].set_xlabel("Arm Index (0 is constant 0, 1-9 are rotting)")
    axes[1].set_ylabel("Regret")
    axes[1].set_xticks(x + width * 2)
    axes[1].set_xticklabels([f"Arm {i}" for i in range(10)])
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig("fig2_10arm.png", dpi=300)
    print("Saved fig2_10arm.png")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
