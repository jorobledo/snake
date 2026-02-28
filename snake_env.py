from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3


@dataclass
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    score: int


class SnakeEnv:
    def __init__(self, grid_size: int = 12, max_steps_without_food: int = 120):
        self.grid_size = grid_size
        self.max_steps_without_food = max_steps_without_food

        self.snake: List[Tuple[int, int]] = []
        self.direction = RIGHT
        self.food = (0, 0)
        self.done = False
        self.score = 0
        self.steps_since_food = 0
        self.total_steps = 0

    @property
    def action_space(self) -> int:
        return 3  # [left turn, straight, right turn]

    @property
    def state_size(self) -> int:
        return 11

    def reset(self) -> np.ndarray:
        center = self.grid_size // 2
        self.snake = [(center, center), (center - 1, center), (center - 2, center)]
        self.direction = RIGHT
        self.score = 0
        self.done = False
        self.steps_since_food = 0
        self.total_steps = 0
        self._place_food()
        return self._get_state()

    def step(self, action: int) -> StepResult:
        if self.done:
            return StepResult(self._get_state(), 0.0, True, self.score)

        self.total_steps += 1
        self.steps_since_food += 1
        self.direction = self._new_direction(action)
        new_head = self._next_head(self.direction)

        reward = -0.01

        if self._is_collision(new_head):
            self.done = True
            reward = -1.0
            return StepResult(self._get_state(), reward, True, self.score)

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            reward = 1.0
            self.steps_since_food = 0
            self._place_food()
        else:
            self.snake.pop()

        if self.steps_since_food >= self.max_steps_without_food:
            self.done = True
            reward = -1.0

        return StepResult(self._get_state(), reward, self.done, self.score)

    def render_ascii(self) -> str:
        board = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        fx, fy = self.food
        board[fy][fx] = "F"
        for i, (x, y) in enumerate(self.snake):
            board[y][x] = "H" if i == 0 else "S"
        lines = [" ".join(row) for row in board]
        return "\n".join(lines)

    def _place_food(self) -> None:
        available = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self.snake
        ]
        self.food = random.choice(available)

    def _next_head(self, direction: int) -> Tuple[int, int]:
        x, y = self.snake[0]
        if direction == UP:
            return x, y - 1
        if direction == RIGHT:
            return x + 1, y
        if direction == DOWN:
            return x, y + 1
        return x - 1, y

    def _new_direction(self, action: int) -> int:
        if action == 1:
            return self.direction
        if action == 0:
            return (self.direction - 1) % 4
        return (self.direction + 1) % 4

    def _is_collision(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        if pos in self.snake[:-1]:
            return True
        return False

    def _danger_in_direction(self, direction: int) -> int:
        return int(self._is_collision(self._next_head(direction)))

    def _food_relative(self) -> Tuple[int, int, int, int]:
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        return (
            int(food_x < head_x),
            int(food_x > head_x),
            int(food_y < head_y),
            int(food_y > head_y),
        )

    def _get_state(self) -> np.ndarray:
        dir_left = (self.direction - 1) % 4
        dir_right = (self.direction + 1) % 4
        food_left, food_right, food_up, food_down = self._food_relative()

        state = np.array(
            [
                self._danger_in_direction(self.direction),
                self._danger_in_direction(dir_left),
                self._danger_in_direction(dir_right),
                int(self.direction == LEFT),
                int(self.direction == RIGHT),
                int(self.direction == UP),
                int(self.direction == DOWN),
                food_left,
                food_right,
                food_up,
                food_down,
            ],
            dtype=np.float32,
        )
        return state
