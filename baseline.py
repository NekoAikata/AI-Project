"""A* baseline agent for the Smart Warehouse AI challenge.

The agent plans a shortest grid path to the pickup, then to the goal.
The environment remains responsible for applying stochastic action slips.
"""

from heapq import heappop, heappush
from itertools import count


class Agent:
    """Shortest-path baseline implementing the challenge's Agent interface."""

    ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
    DELTAS = {
        'UP': (-1, 0),
        'RIGHT': (0, 1),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
    }

    def __init__(self):
        self.grid = None
        self.pickup = None
        self.goal = None
        self.path = []
        self.target = None
        self.last_observation = None

    @staticmethod
    def _manhattan(a, b):
        """Return the Manhattan distance between two grid positions."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _astar(self, start, target):
        """Find a shortest path, returning positions after start through target."""
        if start == target:
            return []

        height = len(self.grid)
        width = len(self.grid[0]) if height else 0
        sequence = count()
        frontier = []
        heappush(frontier, (self._manhattan(start, target), next(sequence), start))
        came_from = {start: None}
        cost_so_far = {start: 0}

        while frontier:
            _, _, current = heappop(frontier)
            if current == target:
                path = []
                while current != start:
                    path.append(current)
                    current = came_from[current]
                path.reverse()
                return path

            for action in self.ACTIONS:
                dr, dc = self.DELTAS[action]
                neighbor = (current[0] + dr, current[1] + dc)
                row, col = neighbor
                if not (0 <= row < height and 0 <= col < width):
                    continue
                if self.grid[row][col] == '#':
                    continue

                new_cost = cost_so_far[current] + 1
                if neighbor in cost_so_far and new_cost >= cost_so_far[neighbor]:
                    continue
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + self._manhattan(neighbor, target)
                heappush(frontier, (priority, next(sequence), neighbor))

        return []

    def reset(self, obs):
        """Initialize a new episode from its first observation."""
        self.grid = tuple(obs['grid'])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.path = []
        self.target = None
        self.last_observation = obs
        self._plan(obs)

    def _plan(self, obs):
        position = tuple(obs['position'])
        self.target = self.goal if obs['carrying'] else self.pickup
        self.path = self._astar(position, self.target)

    def act(self, obs):
        """Return the next cardinal action, replanning from current position."""
        position = tuple(obs['position'])
        target = self.goal if obs['carrying'] else self.pickup

        # The action may slip, so plan from the latest observed position each turn.
        self.target = target
        self.path = self._astar(position, target)

        self.last_observation = obs
        if not self.path:
            # No movement is useful when already at the target or no route exists.
            # Return a legal action to satisfy the evaluator's interface.
            return 'UP'

        next_position = self.path.pop(0)
        dr = next_position[0] - position[0]
        dc = next_position[1] - position[1]
        for action, delta in self.DELTAS.items():
            if delta == (dr, dc):
                return action
        return 'UP'
