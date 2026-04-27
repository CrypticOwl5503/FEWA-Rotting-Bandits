import numpy as np

class FEWA:
    def __init__(self, n_arms, delta_0=1.0, alpha=5.0, sigma=1.0):
        self.k = n_arms
        self.delta_0 = delta_0
        self.alpha = alpha
        self.sigma = sigma
        
        self.pulls = np.zeros(self.k, dtype=int)
        self.prefix_sums = {i: [0.0] for i in range(self.k)}
        self.t = 0
        
    def filter_arms(self, K_h, h, delta_t):
        """
        Algorithm 2: Filter
        """
        c_h_delta = self.sigma * np.sqrt((2.0 / h) * np.log(1.0 / delta_t))
        
        mu_hat = {}
        for i in K_h:
            # average of the last h rewards
            mu_hat[i] = (self.prefix_sums[i][-1] - self.prefix_sums[i][-1-h]) / h
            
        mu_max = max(mu_hat.values())
        
        K_next = []
        for i in K_h:
            if mu_max - mu_hat[i] <= 2 * c_h_delta:
                K_next.append(i)
                
        return K_next
        
    def select_arm(self):
        # Initial phase: pull each arm once
        if self.t < self.k:
            return self.t
            
        delta_t = self.delta_0 / (self.k * (self.t ** self.alpha))
        h = 1
        K_h = list(range(self.k))
        i_t = None
        
        while i_t is None:
            K_next = self.filter_arms(K_h, h, delta_t)
            
            # Check if any arm in the remaining set has exactly 'h' pulls.
            # If so, we cannot use a window larger than 'h' for this arm in the next iteration,
            # so we must stop and pull an arm.
            has_h_pulls = [i for i in K_next if self.pulls[i] == h]
            if len(has_h_pulls) > 0:
                # ties can be broken by selecting the argmin over all K_next
                min_pulls = min(self.pulls[i] for i in K_next)
                candidates = [i for i in K_next if self.pulls[i] == min_pulls]
                i_t = np.random.choice(candidates)
                
            h += 1
            K_h = K_next
                
        return i_t
        
    def update(self, arm, reward):
        self.pulls[arm] += 1
        self.prefix_sums[arm].append(self.prefix_sums[arm][-1] + reward)
        self.t += 1

class EffFEWA:
    """
    Efficient FEWA algorithm (Appendix E).
    Uses a geometric grid of window sizes h = 2^j to achieve O(K log t) time and space complexity.
    """
    def __init__(self, n_arms, delta_0=1.0, alpha=5.0, sigma=1.0):
        self.k = n_arms
        self.delta_0 = delta_0
        self.alpha = alpha
        self.sigma = sigma
        
        self.pulls = np.zeros(self.k, dtype=int)
        self.t = 0
        
        self.sum_all = np.zeros(self.k)
        
        # We maintain statistics for each arm and each j (where window h = 2^j)
        self.s_c = {i: {} for i in range(self.k)}  # latest completed block average
        self.s_p = {i: {} for i in range(self.k)}  # pending sum for current block
        self.c_p = {i: {} for i in range(self.k)}  # number of samples in pending sum

    def select_arm(self):
        # Initial phase: pull each arm once
        if self.t < self.k:
            return self.t
            
        delta_t = self.delta_0 / (self.k * (self.t ** self.alpha))
        K_h = list(range(self.k))
        j = 0
        
        while True:
            h = 2 ** j
            
            # If any active arm doesn't have enough pulls to form a block of size h,
            # we cannot filter with h. We must pull it.
            not_enough_pulls = [i for i in K_h if self.pulls[i] < h]
            if len(not_enough_pulls) > 0:
                min_pulls = min(self.pulls[i] for i in K_h)
                candidates = [i for i in K_h if self.pulls[i] == min_pulls]
                return np.random.choice(candidates)
                
            # Filter K_h using the completed block averages s_c[i][j]
            c_h_delta = self.sigma * np.sqrt((2.0 / h) * np.log(1.0 / delta_t))
            mu_hat = {i: self.s_c[i][j] for i in K_h}
            mu_max = max(mu_hat.values())
            
            K_next = []
            for i in K_h:
                if mu_max - mu_hat[i] <= 2 * c_h_delta:
                    K_next.append(i)
                    
            K_h = K_next
            j += 1

    def update(self, arm, reward):
        self.pulls[arm] += 1
        self.t += 1
        self.sum_all[arm] += reward
        
        # When pulls reaches exactly 2^j, initialize s_c[arm][j] using all samples so far
        if self.pulls[arm] & (self.pulls[arm] - 1) == 0:
            j = int(np.log2(self.pulls[arm]))
            self.s_c[arm][j] = self.sum_all[arm] / self.pulls[arm]
            self.s_p[arm][j] = 0.0
            self.c_p[arm][j] = 0
            
        # Update block statistics for all smaller geometric windows j
        max_j = int(np.floor(np.log2(self.pulls[arm])))
        
        for j in range(max_j):
            h = 2 ** j
            if j not in self.s_p[arm]:
                self.s_p[arm][j] = 0.0
                self.c_p[arm][j] = 0
                
            self.s_p[arm][j] += reward
            self.c_p[arm][j] += 1
            
            # If the pending block has reached size h, complete it
            if self.c_p[arm][j] == h:
                self.s_c[arm][j] = self.s_p[arm][j] / h
                self.s_p[arm][j] = 0.0
                self.c_p[arm][j] = 0
