import numpy as np
import matplotlib.pyplot as plt
from environment import RottingBanditEnv, make_abrupt_decay_arm, make_linear_decay_arm
from fewa import FEWA, EffFEWA
from baselines import UCB1

def run_experiment(env, algo, horizon):
    env.reset()
    rewards = np.zeros(horizon)
    for t in range(horizon):
        action = algo.select_arm()
        reward = env.step(action)
        algo.update(action, reward)
        rewards[t] = reward
    return rewards

def main():
    np.random.seed(42)
    
    # Define arms for the rotting bandit
    # Arm 0 starts good but decays linearly over time
    arm0 = make_linear_decay_arm(initial_mean=0.8, slope=0.0002)
    # Arm 1 starts very good but has a severe abrupt decay at pull 300
    arm1 = make_abrupt_decay_arm(initial_mean=0.9, decay_step=300, decay_amount=0.6)
    # Arm 2 is mediocre but stable
    arm2 = make_linear_decay_arm(initial_mean=0.5, slope=0.0)
    # Arm 3 starts decent and decays slowly
    arm3 = make_linear_decay_arm(initial_mean=0.65, slope=0.0001)
    
    arms = [arm0, arm1, arm2, arm3]
    env = RottingBanditEnv(arms)
    
    horizon = 3000
    n_trials = 10
    
    print("Computing Oracle performance...")
    oracle_expected_rewards = env.simulate_oracle(horizon)
    oracle_cumulative = np.cumsum(oracle_expected_rewards)
    
    fewa_regrets = np.zeros((n_trials, horizon))
    eff_fewa_regrets = np.zeros((n_trials, horizon))
    ucb_regrets = np.zeros((n_trials, horizon))
    
    for trial in range(n_trials):
        print(f"Running Trial {trial+1}/{n_trials}...")
        
        # Run FEWA
        fewa = FEWA(n_arms=len(arms), sigma=0.1)
        fewa_rewards = run_experiment(env, fewa, horizon)
        fewa_regrets[trial] = oracle_cumulative - np.cumsum(fewa_rewards)
        
        # Run EffFEWA
        eff_fewa = EffFEWA(n_arms=len(arms), sigma=0.1)
        eff_fewa_rewards = run_experiment(env, eff_fewa, horizon)
        eff_fewa_regrets[trial] = oracle_cumulative - np.cumsum(eff_fewa_rewards)
        
        # Run UCB1
        ucb = UCB1(n_arms=len(arms), sigma=0.1)
        ucb_rewards = run_experiment(env, ucb, horizon)
        ucb_regrets[trial] = oracle_cumulative - np.cumsum(ucb_rewards)

    avg_fewa_regret = np.mean(fewa_regrets, axis=0)
    avg_eff_fewa_regret = np.mean(eff_fewa_regrets, axis=0)
    avg_ucb_regret = np.mean(ucb_regrets, axis=0)
    
    std_fewa_regret = np.std(fewa_regrets, axis=0) / np.sqrt(n_trials)
    std_eff_fewa_regret = np.std(eff_fewa_regrets, axis=0) / np.sqrt(n_trials)
    std_ucb_regret = np.std(ucb_regrets, axis=0) / np.sqrt(n_trials)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(avg_fewa_regret, label="FEWA", color="blue")
    plt.fill_between(range(horizon), avg_fewa_regret - std_fewa_regret, avg_fewa_regret + std_fewa_regret, color="blue", alpha=0.2)
    
    plt.plot(avg_eff_fewa_regret, label="EFF-FEWA", color="green", linestyle='--')
    plt.fill_between(range(horizon), avg_eff_fewa_regret - std_eff_fewa_regret, avg_eff_fewa_regret + std_eff_fewa_regret, color="green", alpha=0.2)
    
    plt.plot(avg_ucb_regret, label="UCB1", color="red")
    plt.fill_between(range(horizon), avg_ucb_regret - std_ucb_regret, avg_ucb_regret + std_ucb_regret, color="red", alpha=0.2)
    
    plt.title("Cumulative Regret in Rotting Bandits")
    plt.xlabel("Time Step (t)")
    plt.ylabel("Cumulative Regret")
    plt.legend()
    plt.grid(True)
    plt.savefig("regret_plot.png", dpi=300)
    print("Experiment finished. Plot saved as regret_plot.png.")

if __name__ == "__main__":
    main()
