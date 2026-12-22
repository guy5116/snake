<div align="center">

# 🐍 Snake that teaches itself to play

A small neural network learns Snake from scratch by playing eight games at once.<br>
After about ten minutes of training on a normal CPU, it averages **around 400 points**.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Double DQN](https://img.shields.io/badge/Double_DQN-338CED)

<img src="images/gameplay.gif" alt="The snake playing, with a panel showing how it rates each move" width="850">

<sub>Four moments from one ordinary game, which ended at 403 points</sub>

</div>

## Quick start

You need Python 3.10 or newer. No graphics card is required.

```bash
git clone https://github.com/guy5116/snake.git
cd snake
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Watch the trained snake play:**

```bash
python main.py watch
```

**Train your own from zero:**

```bash
python main.py
```

Training saves itself every minute and when you close the window, and picks up where it left off next time.
Once you have trained your own network, `watch` plays that one instead. To start over, delete
`model/latest.pth` and `model/best.pth`.

## Results

| Player | Average score | Best score | Games |
|:--|--:|--:|--:|
| [First version](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) of this project | 108 | 191 | 100 |
| Hand-written rule, no learning | 393 | 547 | 24 |
| **Trained network** | **403** | **579** | 32 |

The hand-written rule takes the shortest safe way to the food, or a random safe move if there is none. It gets the
same safety check as the network, so it shows how much of the score comes from that check: most of it.
The network learned to match the rule, and the gap between the two is too small to call a win.

### A training run

<img src="images/training.png" alt="Score of each game during training, rising from 0 to an average of about 400" width="850">

The first games to *finish* score almost nothing, because only the bad ones end early. Once the snake finds out what
food is worth, the average climbs to around 400. The program draws this graph live while it trains.

## What you see

<img src="images/late-game.png" alt="A late game: a long snake on the left, the decision panel on the right" width="850">

The panel shows each decision as it is made: how much reward the network expects from going straight, right or left,
what lies behind each move, and why it chose the one it did. The three outlined squares are the options, and the
white one is the choice.

During training, the window shows the game for 20 seconds about every two minutes and runs at full speed in between.
Press <kbd>Space</kbd> to keep the game visible.

## How it works

A built-in safety check rules out moves that would trap the snake. Choosing among the rest is up to the network, which
learns only from rewards:

| Event | Reward |
|:--|--:|
| Eats the food | +10 |
| Crashes | −10 |
| Anything else | 0 |

**What it knows.** Before every step, the network receives 20 numbers:

| Inputs | Meaning |
|:--|:--|
| 3 | Is each move blocked? |
| 4 | Which way is it heading? |
| 4 | Which way is the food? |
| 3 | How much room is behind each move? |
| 3 | Can it still reach its own tail after each move? |
| 3 | Is each move on a shortest way to the food? |

**How it learns.** One hidden layer of 256 neurons estimates the future reward of each move. It is trained with
[Double DQN](https://arxiv.org/abs/1509.06461) on random batches of its last 100,000 moves, with a slowly updated copy
of the network providing stable targets.

**How it stays alive.** A snake that can reach its tail always has a way out, because the tail keeps moving. Moves that
would cut it off are ruled out, unless nothing else is left. The first version had no such check, and nearly all of its
games ended with the snake walled in by its own body.

**How it avoids endless loops.** Always taking the top-rated move can make the snake circle forever. When two moves are
rated almost the same, it varies its choice.

## Files

| File | Contents |
|:--|:--|
| `main.py` | The agent, training and watch mode |
| `model.py` | The neural network and its learning step |
| `snake.py` | The game, the window and the look-ahead |
| `helper.py` | The live score graph |
| `model/pretrained.pth` | The trained network from the results above |
| `model/model.pth` | The first version's network, which only works with [that version's code](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) |

The settings worth playing with are at the top of `main.py`: number of snakes, learning rate, exploration and preview
timing. The viewing speed is `SPEED` in `snake.py`.

## Ideas for next time

- Let the network see the whole board, so that it can learn to plan around its own body
- Beat the hand-written rule by a clear margin
- Fill the entire board, which would be 765 points

## Credits and license

This project started from Patrick Loeber's [snake-ai-pytorch](https://github.com/patrickloeber/snake-ai-pytorch)
tutorial, and the basic game and network still build on it.

Released under the [MIT License](LICENSE): use it however you like, as long as you keep the copyright notices.
