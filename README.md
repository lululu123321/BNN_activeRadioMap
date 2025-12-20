# RMIPP-BNN

This project implements a reinforcement-learning-based informative path planning (IPP) pipeline. An attention-based policy selects nodes on a PRM graph, while a U-Net-based neural model estimates the field and uncertainty (via MC dropout) to drive rewards.

## Main components
- `driver.py`: distributed PPO training with Ray.
- `attention_net.py`: attention policy/value network.
- `env.py`: PRM environment, observation updates, and reward.
- `worker.py`: rollout worker that interacts with the environment.
- `eval_worker.py`: greedy evaluation using a saved checkpoint.
- `nerual_ipp.py` and `UNet.py`: neural mapper for prediction + uncertainty.
- `classes/`: PRM utilities (graph, obstacles, helpers).

## Quick start
1) Set dataset paths in `driver.py` or `eval_worker.py` (ground truth, obstacles, transmitter map).
2) Set the pretrained U-Net path in `nerual_ipp.py` (`self.model_path`).
3) Adjust hyperparameters in `parameters.py`.

Run training:
```bash
python driver.py
```

Run evaluation:
```bash
python eval_worker.py
```

