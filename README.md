# Atom

*aka a 1660 Ti and a dream*

While waiting for my main run to grind through, I tried getting creative on my GTX 1660 Ti. This GPU has no tensor cores, so it's pretty useless unless you get creative.

Here's my first attempt.

- **Model:** 388,506-parameter looped MLP + SwiGLU (`d=192`, `ffn=576`, `K=4`) stored as INT8.
- **Footprint:** Only **551 KB**, small enough to fit multiple opponents inside the L2 cache of my CPU or 1660 Ti during rollouts.
- **Training:** Getting **180k steps/s** on a very custom fork of [buta-ppo](https://github.com/ButaMasta/buta-ppo). Started with behavioral cloning (BC) of Galactus, then ran the same PPO recipe my main run uses.
- **Runtime:** Pure NumPy inference (`src/bot.py`) + the 551 KB `src/atom.bin` checkpoint — no PyTorch, no GPU required.

## New model on the Pareto front

![Atom on the 1v1 Pareto frontier](atom_1v1_frontier.png)

*Shipped checkpoint: `cand_u371910.bin` — 36.6B steps, 0.389M weights (551 KB INT8), ~1357 1v1 MMR.*

## Running Locally (RLBot v5)

```bash
pip install -r requirements.txt
```

Then add `src/bot.toml` in the RLBot v5 GUI.

## Building for RLBot Pack

With Docker running and [Bob](https://github.com/RLBot/bob) installed:

```bash
bob build bob.toml
```
