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

### 1v1 Head-to-Head vs. Public RLBot Pack Bots

4 × 5-minute 1v1 matches per opponent in RocketSim (`cand_u371910.bin`, greedy):

| Opponent | W–L | Goals (GF–GA) | Goal Share |
| --- | :---: | :---: | :---: |
| Ducky | 4–0 | 48–12 | 80.0% |
| Nexto | 4–0 | 48–20 | 70.6% |
| Ripple v1.0 | 3–1 | 36–19 | 65.5% |
| LeBot+ (SeerV4) | 4–0 | 20–11 | 64.5% |
| SeerV6 32400 | 3–1 | 23–13 | 63.9% |
| Rain | 3–1 | 27–19 | 58.7% |
| Ripple v1.1 | 2–2 | 23–20 | 53.5% |
| QuestionMark (?) | 1–3 | 20–23 | 46.5% |
| Fury | 0–4 | 21–35 | 37.5% |
| ChronosV2.1 | 0–4 | 15–56 | 21.1% |
| Megabyte | 0–4 | 10–45 | 18.2% |
| Dice | 0–4 | 9–41 | 18.0% |
| Kira | 0–4 | 9–42 | 17.6% |
| GalactusV2 | 0–4 | 9–64 | 12.3% |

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
