from __future__ import annotations

import argparse
import os
import time
from collections import deque
from statistics import mean

from dqn_agent import DQNAgent
from snake_env import SnakeEnv


def evaluate(env: SnakeEnv, agent: DQNAgent, episodes: int = 1, render: bool = False, delay: float = 0.05) -> float:
    scores = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            step = env.step(action)
            state = step.state
            done = step.done
            if render:
                os.system("clear")
                print(env.render_ascii())
                print(f"score={step.score}")
                time.sleep(delay)
        scores.append(env.score)
    return float(mean(scores))


def train(args: argparse.Namespace) -> None:
    env = SnakeEnv(grid_size=args.grid_size, max_steps_without_food=args.max_steps_without_food)
    agent = DQNAgent(
        state_size=env.state_size,
        action_size=env.action_space,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        epsilon_decay=args.epsilon_decay,
        epsilon_end=args.epsilon_min,
        target_update_every=args.target_update_every,
    )

    best_score = 0
    rolling_scores = deque(maxlen=100)
    rolling_rewards = deque(maxlen=100)
    losses = deque(maxlen=1000)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.select_action(state)
            step = env.step(action)
            agent.store(state, action, step.reward, step.state, step.done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            state = step.state
            done = step.done
            total_reward += step.reward

        agent.decay_epsilon()
        rolling_scores.append(env.score)
        rolling_rewards.append(total_reward)

        if env.score > best_score:
            best_score = env.score
            agent.save(os.path.join(args.checkpoint_dir, "best_model.pt"))

        if episode % args.log_every == 0:
            avg_score = mean(rolling_scores) if rolling_scores else 0.0
            avg_reward = mean(rolling_rewards) if rolling_rewards else 0.0
            avg_loss = mean(losses) if losses else 0.0
            print(
                f"[ep {episode:5d}] "
                f"score={env.score:2d} best={best_score:2d} "
                f"avg100_score={avg_score:6.2f} avg100_reward={avg_reward:7.3f} "
                f"epsilon={agent.epsilon:6.3f} loss={avg_loss:7.4f}"
            )

        if episode % args.eval_every == 0:
            eval_score = evaluate(env, agent, episodes=args.eval_episodes, render=False)
            print(f"  eval over {args.eval_episodes} episode(s): avg score={eval_score:.2f}")

        if args.watch_every > 0 and episode % args.watch_every == 0:
            print(f"\nWatching greedy policy at episode {episode}")
            evaluate(env, agent, episodes=1, render=True, delay=args.render_delay)
            print("Resuming training...\n")

        if episode % args.save_every == 0:
            agent.save(os.path.join(args.checkpoint_dir, f"checkpoint_ep_{episode}.pt"))

    agent.save(os.path.join(args.checkpoint_dir, "final_model.pt"))
    print("Training complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN agent to play Snake.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--max-steps-without-food", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--target-update-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--watch-every", type=int, default=200)
    parser.add_argument("--render-delay", type=float, default=0.04)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
