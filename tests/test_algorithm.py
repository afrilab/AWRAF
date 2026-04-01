"""
tests/test_algorithm.py
-----------------------
Unit tests for RLAgent (Q-learning implementation).
"""

import numpy as np
import pytest

from awraf.algorithm import RLAgent


class TestRLAgentInit:
    def test_q_table_shape(self):
        agent = RLAgent(state_space_size=10, action_space_size=4)
        assert agent.q_table.shape == (10, 4)

    def test_q_table_initially_zero(self):
        agent = RLAgent(state_space_size=10, action_space_size=4)
        assert np.all(agent.q_table == 0.0)

    def test_action_space_size_stored(self):
        agent = RLAgent(state_space_size=5, action_space_size=3)
        assert agent.action_space_size == 3


class TestExploreExploit:
    def test_full_exploration(self):
        """With epsilon=1 every action should be random (not always argmax)."""
        agent = RLAgent(state_space_size=5, action_space_size=4, epsilon=1.0)
        # Give one action a very high Q-value
        agent.q_table[0, 2] = 999.0
        actions = [agent.choose_action(0) for _ in range(200)]
        # With epsilon=1 all actions should appear (uniform random)
        unique = set(actions)
        assert len(unique) > 1, "Exploration: should not always choose the same action"

    def test_full_exploitation(self):
        """With epsilon=0 the agent must always choose the greedy action."""
        agent = RLAgent(state_space_size=5, action_space_size=4, epsilon=0.0)
        agent.q_table[0, 3] = 10.0  # best action for state 0 is 3
        for _ in range(50):
            assert agent.choose_action(0) == 3

    def test_action_within_bounds(self):
        agent = RLAgent(state_space_size=75, action_space_size=10, epsilon=0.5)
        for state in range(75):
            action = agent.choose_action(state)
            assert 0 <= action < 10


class TestQTableUpdates:
    def test_q_value_moves_toward_reward(self):
        """After an update the Q-value should shift toward the observed reward."""
        agent = RLAgent(state_space_size=5, action_space_size=3, learning_rate=0.5, epsilon=0.0)
        old_val = agent.q_table[0, 1]  # 0.0
        # Positive reward with no next-state value → new_val = 0.5 * 0 + 0.5 * 1.0 = 0.5
        agent.update_q_table(state=0, action=1, reward=1.0, next_state=2)
        assert agent.q_table[0, 1] > old_val

    def test_negative_reward_decreases_q(self):
        agent = RLAgent(state_space_size=5, action_space_size=3, learning_rate=1.0, epsilon=0.0)
        agent.update_q_table(state=0, action=0, reward=-1.0, next_state=1)
        assert agent.q_table[0, 0] < 0.0

    def test_q_table_bellman_value(self):
        """Verify one Bellman update numerically."""
        lr, gamma = 0.5, 0.9
        agent = RLAgent(state_space_size=3, action_space_size=2,
                        learning_rate=lr, discount_factor=gamma, epsilon=0.0)
        # Set next-state max Q
        agent.q_table[1, 0] = 2.0

        reward = 1.0
        expected = (1 - lr) * 0.0 + lr * (reward + gamma * 2.0)  # = 1.45
        agent.update_q_table(state=0, action=0, reward=reward, next_state=1)
        assert abs(agent.q_table[0, 0] - expected) < 1e-9
