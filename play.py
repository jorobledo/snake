from __future__ import annotations

import argparse
import os
import time

from dqn_agent import DQNAgent
from snake_env import SnakeEnv


def play(args: argparse.Namespace) -> None:
    env = SnakeEnv(grid_size=args.grid_size, max_steps_without_food=args.max_steps_without_food)
    agent = DQNAgent(state_size=env.state_size, action_size=env.action_space)
    agent.load(args.model_path)

    for game in range(1, args.games + 1):
        state = env.reset()
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            step = env.step(action)
            state = step.state
            if args.render:
                os.system("clear")
                print(f"Game {game}/{args.games}")
                print(env.render_ascii())
                print(f"Score: {step.score}")
                time.sleep(args.delay)
            done = step.done
        print(f"Game {game} finished with score {env.score}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Snake with a trained DQN model.")
    parser.add_argument("--model-path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--max-steps-without-food", type=int, default=150)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--delay", type=float, default=0.06)
    return parser.parse_args()


if __name__ == "__main__":
    play(parse_args())
