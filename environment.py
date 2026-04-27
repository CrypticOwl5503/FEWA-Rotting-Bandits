import numpy as np

class RottingArm:
    def __init__(self, initial_mean, decay_function, noise_std=1.0):
        """
        initial_mean: float, base expected value at n=0
        decay_function: function, takes `n` (number of pulls) and returns the decayed amount (should be >= 0).
                        The expected value at n pulls is initial_mean - decay_function(n).
        noise_std: float, standard deviation of the sub-Gaussian noise (we use Gaussian here for simplicity).
        """
        self.initial_mean = initial_mean
        self.decay_function = decay_function
        self.noise_std = noise_std
        self.pulls = 0

    def expected_reward(self, pulls=None):
        n = self.pulls if pulls is None else pulls
        # ensure decay_function(n) is non-decreasing over n to be a valid rotting arm
        return self.initial_mean - self.decay_function(n)

    def pull(self):
        mean = self.expected_reward()
        reward = np.random.normal(loc=mean, scale=self.noise_std)
        self.pulls += 1
        return reward

    def reset(self):
        self.pulls = 0


class RottingBanditEnv:
    def __init__(self, arms):
        self.arms = arms
        self.k = len(arms)

    def step(self, action):
        """
        action: int, index of the arm to pull
        Returns: float, the observed reward
        """
        return self.arms[action].pull()

    def get_optimal_reward(self):
        """
        According to the paper (Proposition 1, Heidari et al. 2016), the optimal policy
        is greedy at each round given the true expected values:
        \pi*(t) = \arg\max_i \mu_i(N_{i,t})
        Returns the expected reward of pulling the current best arm without advancing the environment state.
        """
        means = [arm.expected_reward() for arm in self.arms]
        return max(means)
    
    def simulate_oracle(self, horizon):
        """
        Simulate the oracle policy for `horizon` steps and return the cumulative optimal expected reward.
        The oracle knows the exact expected rewards and pulls the arm with the highest current expected reward.
        Returns the sequence of optimal expected rewards.
        """
        pulls = np.zeros(self.k, dtype=int)
        optimal_expected_rewards = np.zeros(horizon)
        
        for t in range(horizon):
            means = [arm.expected_reward(pulls=pulls[i]) for i, arm in enumerate(self.arms)]
            best_arm = np.argmax(means)
            optimal_expected_rewards[t] = means[best_arm]
            pulls[best_arm] += 1
            
        return optimal_expected_rewards

    def reset(self):
        for arm in self.arms:
            arm.reset()

def make_abrupt_decay_arm(initial_mean, decay_step, decay_amount, noise_std=0.1):
    def decay_func(n):
        return decay_amount if n >= decay_step else 0.0
    return RottingArm(initial_mean, decay_func, noise_std)

def make_linear_decay_arm(initial_mean, slope, noise_std=0.1):
    def decay_func(n):
        return slope * n
    return RottingArm(initial_mean, decay_func, noise_std)
