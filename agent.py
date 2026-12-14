"""SMART WAREHOUSE AI CHALLENGE — STUDENT SUBMISSION

Submit this file only. You may use ANY AI algorithm or combination of algorithms.
Do not change the public class and method names below.

Interface:
    agent = Agent()
    agent.reset(obs)          # called at the beginning of EVERY evaluation episode
    action = agent.act(obs)   # called each turn; must return one of ACTIONS

Actions: 'UP', 'RIGHT', 'DOWN', 'LEFT'. Standard library is sufficient.
Do not alter core/ or use unknown future random outcomes or evaluation seeds.

Observation keys (documented by core/environment.py):
  grid, position, carrying, pickup, goal, step, steps_remaining,
  slip_probability, rewards, actions, map_name

IMPORTANT: Evaluation creates a NEW Agent for each episode. If you need training,
perform it inside your agent (e.g. in __init__/reset) using permitted information,
without inspecting future random draws or altering evaluation environments.
"""

from core.environment import ACTIONS, Config, Warehouse


class Agent:
    """Finite GridWorld MDP solved with discounted value iteration."""

    def __init__(self):
        self.grid = ()
        self.pickup = (0, 0)
        self.goal = (0, 0)
        self.policy = {}
        self.environment = None
        self.gamma = 0.99

    def reset(self, obs):
        """Construct the transition model and optimal policy for this map."""
        self.grid = tuple(obs['grid'])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        rewards = obs['rewards']
        config = Config(
            slip_probability=float(obs['slip_probability']),
            max_steps=int(obs['step']) + int(obs['steps_remaining']),
            step_penalty=float(rewards['step']),
            collision_penalty=float(rewards['collision']),
            pickup_reward=float(rewards['pickup']),
            delivery_reward=float(rewards['delivery']),
            shaping_weight=float(rewards['shaping_weight']),
        )
        self.environment = Warehouse(
            map_name=obs.get('map_name', 'warehouse_a'),
            grid=self.grid,
            config=config,
        )

        self.policy = self._value_iteration()

    def act(self, obs):
        """Select the precomputed MDP-optimal action for the observed state."""
        row, col = obs['position']
        state = (row, col, bool(obs['carrying']))
        return self.policy[state]

    def _value_iteration(self, tolerance=1e-8, max_iterations=10000):
        """Maximize expected discounted return over position and cargo states."""
        states = self.environment.all_states()
        values = {state: 0.0 for state in states}
        policy = {}

        for _ in range(max_iterations):
            updated_values = {}
            updated_policy = {}
            largest_change = 0.0

            for state in states:
                if self.environment.terminal(state):
                    updated_values[state] = 0.0
                    updated_policy[state] = ACTIONS[0]
                    continue

                best_action = ACTIONS[0]
                best_value = float('-inf')
                for action in ACTIONS:
                    expected_return = 0.0
                    for probability, next_state, reward, terminal in (
                        self.environment.transition_outcomes(state, action)
                    ):
                        future_value = 0.0 if terminal else self.gamma * values[next_state]
                        expected_return += probability * (reward + future_value)

                    if expected_return > best_value:
                        best_value = expected_return
                        best_action = action

                updated_values[state] = best_value
                updated_policy[state] = best_action
                largest_change = max(largest_change, abs(best_value - values[state]))

            values = updated_values
            policy = updated_policy
            if largest_change < tolerance:
                break

        return policy
