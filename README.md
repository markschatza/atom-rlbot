# Atom

*aka a 1660 Ti and a dream*

While waiting for my main run to grind through, I tried getting creative on my GTX 1660 Ti. This GPU has no tensor cores, so it's pretty useless unless you get creative.

Here's my first attempt.

- **Model:** 388,506-parameter looped MLP + SwiGLU (`d=192`, `ffn=576`, `K=4`) stored as INT8.
- **Footprint:** Only **551 KB**, small enough to fit multiple opponents inside the L2 cache of my CPU or 1660 Ti during rollouts.
- **Training:** Started on a GTX 1660 Ti at **180k steps/s** on a custom fork of [buta-ppo](https://github.com/ButaMasta/buta-ppo) (BC of Galactus → PPO to `36.6B` steps / ~1357 MMR), then scaled to `77.2B` steps with pure goal-only RL in GPU CARL (**1.77M steps/s** on a rented RTX 4070 Super, ~\$0.85 total) using self-play + PFSP + GPU `ChronosV2.1`, `Dice`, and `Kira`.
- **Runtime:** Pure NumPy inference (`src/bot.py`) + the 551 KB `src/atom.bin` checkpoint — no PyTorch, no GPU required.

## New model on the Pareto front

![Atom on the 1v1 Pareto frontier](atom_1v1_frontier.png)

*Shipped checkpoint: `rl_u424321.bin` — 77.2B steps, 0.389M weights (551 KB INT8), ~1536 1v1 MMR (1539.9 internal ladder Elo; +179 MMR over `cand_u371910.bin`).*

### 1v1 Head-to-Head vs. Public RLBot Pack Bots

4 × 5-minute 1v1 matches per opponent in RocketSim (`rl_u424321.bin`, greedy) — **44–12 overall (78.6% match WR, 542–214 goals / 71.7% goal share)**:

| Opponent | W–L | Goals (GF–GA) | Goal Share |
| --- | :---: | :---: | :---: |
| Ducky | 4–0 | 64–3 | 95.5% |
| SeerV6 32400 | 4–0 | 49–3 | 94.2% |
| LeBot+ (SeerV4) | 4–0 | 43–5 | 89.6% |
| Nexto | 4–0 | 69–11 | 86.2% |
| QuestionMark (?) | 4–0 | 32–6 | 84.2% |
| Dice | 4–0 | 38–9 | 80.8% |
| Ripple v1.0 | 4–0 | 40–10 | 80.0% |
| Ripple v1.1 | 4–0 | 40–10 | 80.0% |
| Kira | 4–0 | 32–14 | 69.6% |
| Megabyte | 3–1 | 32–20 | 61.5% |
| Rain | 3–1 | 32–23 | 58.2% |
| Fury | 2–2 | 29–26 | 52.7% |
| ChronosV2.1 | 1–3 | 29–31 | 48.3% |
| GalactusV2 | 0–4 | 13–43 | 23.2% |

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
