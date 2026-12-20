import unittest
from pathlib import Path
from core.environment import Warehouse, Config, ACTIONS, MAPS
from core.runner import run_episode, load_agent, evaluate


class EnvironmentTests(unittest.TestCase):
    def test_maps(self):
        for name in MAPS:
            env = Warehouse(name)
            self.assertEqual(len(env.all_states()), 2 *
                             sum(ch != '#' for row in env.grid for ch in row))

    def test_transition_distribution(self):
        for name in MAPS:
            env = Warehouse(name)
            for state in env.all_states():
                for action in ACTIONS:
                    self.assertAlmostEqual(
                        sum(p for p, *_ in env.transition_outcomes(state, action)), 1)

    def test_pickup_and_delivery(self):
        env = Warehouse('warehouse_a', config=Config(slip_probability=0))
        r, c = env.pickup
        ns, reward = env.move((r, c - 1, False), 'RIGHT')
        self.assertTrue(ns[2])
        self.assertGreater(reward, 1)
        r, c = env.goal
        ns, reward = env.move((r, c - 1, True), 'RIGHT')
        self.assertTrue(env.terminal(ns))
        self.assertGreater(reward, 9)

    def test_student_agent_protocol(self):
        cls = load_agent(Path(__file__).resolve().parents[1] / 'agent.py')
        output = run_episode(cls, map_name='warehouse_a',
                             seed=0, slip_probability=0)
        self.assertTrue(output['success'])
        self.assertGreater(output['steps'], 0)
        self.assertLessEqual(output['steps'], 100)
        self.assertEqual(len(output['trajectory']), output['steps'] + 1)

    def test_collision_and_out_of_bounds(self):
        env = Warehouse(
            'warehouse_a',
            config=Config(slip_probability=0, collision_penalty=-0.5),
        )
        wall_row, wall_col = env.start
        state = (wall_row, wall_col, False)

        wall_state, wall_reward = env.move(state, 'UP')
        self.assertEqual(wall_state, state)
        self.assertAlmostEqual(wall_reward, -0.6)

        wall_state, wall_reward = env.move(state, 'LEFT')
        self.assertEqual(wall_state, state)
        self.assertAlmostEqual(wall_reward, -0.6)

    def test_transition_distribution_with_slip(self):
        env = Warehouse(
            'warehouse_a',
            config=Config(slip_probability=0.2),
        )
        outcomes = env.transition_outcomes(
            (env.start[0], env.start[1], False), 'RIGHT')
        self.assertAlmostEqual(
            sum(probability for probability, *_ in outcomes), 1.0)

        probabilities = sorted(probability for probability, *_ in outcomes)
        if len(probabilities) == 2:
            self.assertAlmostEqual(max(probabilities), 0.8)
            self.assertAlmostEqual(min(probabilities), 0.2)
        else:
            self.assertTrue(any(abs(probability - 0.8) <
                            1e-9 for probability in probabilities))
            self.assertTrue(any(abs(probability - 0.1) <
                            1e-9 for probability in probabilities))

    def test_episode_timeout_and_step_after_finished(self):
        env = Warehouse(
            'warehouse_a',
            seed=0,
            config=Config(slip_probability=0, max_steps=2),
        )

        env.reset()
        env.step('RIGHT')
        _, _, done, info = env.step('DOWN')

        self.assertTrue(done)
        self.assertTrue(info['timeout'])
        self.assertFalse(info['success'])
        self.assertEqual(info['steps'], 2)
        with self.assertRaisesRegex(RuntimeError, 'Episode already finished'):
            env.step('RIGHT')

    def test_reset_restores_episode_state_and_seed(self):
        env = Warehouse(
            'warehouse_a',
            seed=1,
            config=Config(slip_probability=0.2, max_steps=5),
        )

        env.reset(seed=123)
        first_trace = [env.step('RIGHT') for _ in range(4)]

        env.reset(seed=123)
        second_trace = [env.step('RIGHT') for _ in range(4)]

        self.assertEqual(first_trace, second_trace)
        self.assertEqual(env.seed, 123)

        env.reset(seed=123)
        self.assertEqual(env.state[0:2], env.start)
        self.assertFalse(env.state[2])
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.total_reward, 0)
        self.assertFalse(env.done)

    def test_seed_reproducibility(self):
        def trace():
            env = Warehouse(seed=123)
            return [env.step('RIGHT') for _ in range(6)]
        self.assertEqual(trace(), trace())

    def test_student_agent_protocol(self):
        cls = load_agent(Path(__file__).resolve().parents[1] / 'agent.py')
        output = run_episode(cls, map_name='warehouse_a',
                             seed=0, slip_probability=0)
        self.assertEqual(output['steps'], 100)  # placeholder action UP
        self.assertFalse(output['success'])
        self.assertEqual(len(output['trajectory']), 101)

    def test_arbitrary_agent_supported_without_algorithm_argument(self):
        class DownAgent:
            def __init__(self): self.count = 0
            def reset(self, obs): self.count = 0
            def act(self, obs): self.count += 1; return 'DOWN'
        report = evaluate(
            DownAgent, maps=['warehouse_a', 'warehouse_b'], seeds=[0, 1])
        self.assertEqual(report['episodes'], 4)
        self.assertIn('mean_steps_successful', report)
        self.assertEqual(report['maps'], ['warehouse_a', 'warehouse_b'])

    def test_invalid_action_fails(self):
        class BadAgent:
            def reset(self, obs): pass
            def act(self, obs): return 'TELEPORT'
        with self.assertRaisesRegex(ValueError, 'expected one of'):
            run_episode(BadAgent)


if __name__ == '__main__':
    unittest.main()
