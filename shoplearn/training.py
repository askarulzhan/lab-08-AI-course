"""The Q-learning loop of run_q_learning, split so that it can stop and continue."""

import numpy as np

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


class Trainer:
    """Everything the learner needs to continue: settings, Q, visits, shop and agent rng."""

    def __init__(self, fee, seed, alpha=0.5, half_life=50.0, epsilon=0.2):
        """Start fresh, exactly as run_q_learning does before its loop."""
        self.fee = fee
        self.seed = seed
        self.alpha = alpha
        self.half_life = half_life
        self.epsilon = epsilon
        self.days_trained = 0

        self.params = core.ShopParams(order_fixed_cost=fee)
        self.mask = core.legal_mask(self.params)

        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = core.InventoryEnv(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.env.reset(seed=env_seed)

    def train(self, days):
        """Live in the shop for `days` more days (same steps as run_q_learning)."""
        state = self.env.get_state()["stock"]
        for _ in range(days):
            action = int(epsilon_greedy(self.q, state, self.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.alpha / (1.0 + self.visits[state, action] / self.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()  # seed=None keeps the demand stream going
        self.days_trained += days