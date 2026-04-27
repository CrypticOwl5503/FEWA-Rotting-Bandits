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
    for t in range(horizon):
        action = algo.select_arm()
        reward = env.step(action)
        algo.update(action, reward)
        rewards[t] = reward
    return rewards

def arm1_decay(n):
    return 0.0

class Arm2Decay:
    def __init__(self, L, T):
        self.L = L
        self.T = T
    def __call__(self, n):
        return self.L if n >= self.T / 4 else 0.0

def create_2_arm_env(L, T):
    arm1 = RottingArm(initial_mean=0.0, decay_function=arm1_decay, noise_std=1.0)
    arm2 = RottingArm(initial_mean=L/2.0, decay_function=Arm2Decay(L, T), noise_std=1.0)
    return RottingBanditEnv([arm1, arm2])

def run_single_trial(trial_idx, L, horizon):
    # Set unique seed per process
    np.random.seed(trial_idx + int(L * 100))
    
    env = create_2_arm_env(L, horizon)
    oracle_expected_rewards = env.simulate_oracle(horizon)
    oracle_cumulative = np.cumsum(oracle_expected_rewards)
    
    algos = {
        'EFF-FEWA': EffFEWA(n_arms=2, sigma=1.0),
        'UCB1': UCB1(n_arms=2, sigma=1.0),
        'SW-UCB': SW_UCB(n_arms=2, window_size=1000, sigma=1.0),
        'D-UCB': D_UCB(n_arms=2, gamma=0.99, sigma=1.0),
        'wSWA': wSWA(n_arms=2, alpha=0.2)
    }
    
    trial_regrets = {}
    for name, algo in algos.items():
        rewards = run_experiment(env, algo, horizon)
        trial_regrets[name] = oracle_cumulative - np.cumsum(rewards)
        
    return trial_regrets

def simulate_setting_parallel(L, horizon, n_trials):
    print(f"Simulating 2-arm setting with L={L} across {n_trials} trials...")
    pool = mp.Pool(mp.cpu_count())
    func = partial(run_single_trial, L=L, horizon=horizon)
    
    results = pool.map(func, range(n_trials))
    pool.close()
    pool.join()
    
    # Aggregate
    algos = ['EFF-FEWA', 'UCB1', 'SW-UCB', 'D-UCB', 'wSWA']
    aggregated = {name: np.zeros((n_trials, horizon)) for name in algos}
    
    for i, res in enumerate(results):
        for name in algos:
            aggregated[name][i] = res[name]
            
    return {
        name: (np.mean(aggregated[name], axis=0), np.std(aggregated[name], axis=0) / np.sqrt(n_trials))
        for name in algos
    }

def main():
    np.random.seed(42)
    horizon = 10000
    n_trials = 500  # Publication quality
    
    # 1. Regret vs L
    L_values = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    final_regrets = {algo: [] for algo in ['EFF-FEWA', 'UCB1', 'SW-UCB', 'D-UCB', 'wSWA']}
    final_regrets_std = {algo: [] for algo in ['EFF-FEWA', 'UCB1', 'SW-UCB', 'D-UCB', 'wSWA']}
    
    # Store L=0.2 and L=4.24 results to avoid recomputing if they overlap
    results_L02 = None
    results_L424 = None
    
    for L in L_values:
        res = simulate_setting_parallel(L, horizon, n_trials)
        if L == 0.2:
            results_L02 = res
            
        for algo in final_regrets.keys():
            final_regrets[algo].append(res[algo][0][-1])
            final_regrets_std[algo].append(res[algo][1][-1])
            
    # 2. Regret over time for L=0.2 (already computed if in L_values)
    if results_L02 is None:
        results_L02 = simulate_setting_parallel(0.2, horizon, n_trials)
    
    # 3. Regret over time for L=4.24
    results_L424 = simulate_setting_parallel(4.24, horizon, n_trials)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Subplot 1: Regret vs L
    for algo in final_regrets.keys():
        axes[0].errorbar(L_values, final_regrets[algo], yerr=final_regrets_std[algo], label=algo, marker='o')
    axes[0].set_title("Regret at T=10000 vs L")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("Cumulative Regret")
    axes[0].set_xscale('log')
    axes[0].legend()
    axes[0].grid(True)
    
    # Subplot 2: Regret over time for L=0.2
    for algo, (mean, std) in results_L02.items():
        axes[1].plot(mean, label=algo)
        axes[1].fill_between(range(horizon), mean - std, mean + std, alpha=0.2)
    axes[1].set_title("Regret over time (L=0.2, Worst case)")
    axes[1].set_xlabel("Time Step (t)")
    axes[1].set_ylabel("Cumulative Regret")
    axes[1].legend()
    axes[1].grid(True)
    
    # Subplot 3: Regret over time for L=4.24
    for algo, (mean, std) in results_L424.items():
        axes[2].plot(mean, label=algo)
        axes[2].fill_between(range(horizon), mean - std, mean + std, alpha=0.2)
    axes[2].set_title("Regret over time (L=4.24)")
    axes[2].set_xlabel("Time Step (t)")
    axes[2].set_ylabel("Cumulative Regret")
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig("fig1_2arm.png", dpi=300)
    print("Saved fig1_2arm.png")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
