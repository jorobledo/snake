# Snake RL (PyTorch)

Simple Snake game environment + DQN training loop in PyTorch.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

You will see:
- training logs (`score`, rolling averages, epsilon, loss)
- periodic evaluation scores
- optional live ASCII gameplay playback every `--watch-every` episodes

Example with more frequent visual playback:

```bash
python train.py --episodes 3000 --watch-every 100 --log-every 10
```

## Play with a saved model

```bash
python play.py --model-path checkpoints/best_model.pt --render
```

## Notes

- Model checkpoints are written to `checkpoints/`
- Best model during training: `checkpoints/best_model.pt`
- Final model: `checkpoints/final_model.pt`
