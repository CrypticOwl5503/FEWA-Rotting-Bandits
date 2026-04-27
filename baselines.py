import numpy as np

class UCB1:
    def __init__(self, n_arms, sigma=1.0):
        self.k = n_arms
        self.sigma = sigma
        self.pulls = np.zeros(self.k, dtype=int)
        self.sums = np.zeros(self.k, dtype=float)
        self.t = 0
        
    def select_arm(self):
        if self.t < self.k:
            return self.t
            
        ucb_values = np.zeros(self.k)
        for i in range(self.k):
            mean = self.sums[i] / self.pulls[i]
            # UCB1 exploration term
            # Assuming sub-Gaussian with parameter sigma
            exploration = self.sigma * np.sqrt(2 * np.log(self.t) / self.pulls[i])
            ucb_values[i] = mean + exploration
            
        return np.argmax(ucb_values)
        
    def update(self, arm, reward):
        self.pulls[arm] += 1
        self.sums[arm] += reward
        self.t += 1

from collections import deque

class SW_UCB:
    def __init__(self, n_arms, window_size, sigma=1.0):
        self.k = n_arms
        self.w = window_size
        self.sigma = sigma
        self.t = 0
        self.history = deque(maxlen=window_size)
        self.pulls = np.zeros(self.k)
        self.sums = np.zeros(self.k)
        
    def select_arm(self):
        if self.t < self.k:
            return self.t
            
        ucb_values = np.zeros(self.k)
        for i in range(self.k):
            if self.pulls[i] == 0:
                return i
            mean = self.sums[i] / self.pulls[i]
            exploration = self.sigma * np.sqrt(2 * np.log(min(self.t, self.w)) / self.pulls[i])
            ucb_values[i] = mean + exploration
            
        return np.argmax(ucb_values)
        
    def update(self, arm, reward):
        if len(self.history) == self.w:
            old_arm, old_reward = self.history[0]
            self.pulls[old_arm] -= 1
            self.sums[old_arm] -= old_reward
            
        self.history.append((arm, reward))
        self.pulls[arm] += 1
        self.sums[arm] += reward
        self.t += 1

class D_UCB:
    def __init__(self, n_arms, gamma, sigma=1.0):
        self.k = n_arms
        self.gamma = gamma
        self.sigma = sigma
        self.pulls_gamma = np.zeros(self.k)
        self.sums_gamma = np.zeros(self.k)
        self.t = 0
        
    def select_arm(self):
        if self.t < self.k:
            return self.t
            
        n_t_gamma = np.sum(self.pulls_gamma)
        ucb_values = np.zeros(self.k)
        
        for i in range(self.k):
            if self.pulls_gamma[i] == 0:
                return i
            mean = self.sums_gamma[i] / self.pulls_gamma[i]
            exploration = self.sigma * np.sqrt(2 * np.log(n_t_gamma) / self.pulls_gamma[i])
            ucb_values[i] = mean + exploration
            
        return np.argmax(ucb_values)
        
    def update(self, arm, reward):
        self.pulls_gamma *= self.gamma
        self.sums_gamma *= self.gamma
        
        self.pulls_gamma[arm] += 1
        self.sums_gamma[arm] += reward
        self.t += 1

class SWA:
    def __init__(self, n_arms, window_size):
        self.k = n_arms
        self.w = window_size
        self.t = 0
        self.history = {i: deque(maxlen=window_size) for i in range(self.k)}
        self.sums = np.zeros(self.k)
        
    def select_arm(self):
        if self.t < self.k:
            return self.t
            
        averages = np.zeros(self.k)
        for i in range(self.k):
            if len(self.history[i]) == 0:
                return i
            averages[i] = self.sums[i] / len(self.history[i])
            
        # Tie-breaking randomly among the best
        best_val = np.max(averages)
        best_arms = np.where(averages == best_val)[0]
        return np.random.choice(best_arms)
        
    def update(self, arm, reward):
        if len(self.history[arm]) == self.w:
            old_reward = self.history[arm][0]
            self.sums[arm] -= old_reward
            
        self.history[arm].append(reward)
        self.sums[arm] += reward
        self.t += 1

class wSWA:
    def __init__(self, n_arms, alpha=0.2):
        self.k = n_arms
        self.alpha = alpha
        self.global_t = 0
        self.epoch_t = 0
        self.m = 0
        self.T_m = 2 ** self.m
        self.current_swa = self._create_swa()
        
    def _create_swa(self):
        w_m = max(1, int(np.ceil(self.alpha * (self.T_m ** (2/3)))))
        return SWA(self.k, w_m)
        
    def select_arm(self):
        return self.current_swa.select_arm()
        
    def update(self, arm, reward):
        self.current_swa.update(arm, reward)
        self.global_t += 1
        self.epoch_t += 1
        
        if self.epoch_t >= self.T_m:
            self.m += 1
            self.T_m = 2 ** self.m
            self.epoch_t = 0
            self.current_swa = self._create_swa()
