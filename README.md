<div align="center">

# 🐍 Snake that teaches itself to play

A small neural network learns the basics of Snake from scratch, then a second one that sees the whole board builds on it.<br>
After about 45 minutes of training on a normal CPU, it averages **around 620 points** out of a possible 765.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Double DQN](https://img.shields.io/badge/Double_DQN-338CED)
![PPO](https://img.shields.io/badge/PPO-338CED)

<img src="images/gameplay.gif" alt="The snake playing, with a panel showing how it rates each move" width="850">

<sub>Four moments from one ordinary game, which ended at 648 points</sub>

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

A good game takes about half an hour at normal speed. Press <kbd>→</kbd> to speed it up, step by step, to 16x and then
as fast as your computer can play, and <kbd>←</kbd> to slow it down again.

**Train your own from zero:**

```bash
python main.py          # stage 1: a small network learns the basics, about 10 minutes
python main.py board    # stage 2: the board network builds on it, about 35 minutes
```

Training saves itself every minute and when you close the window, and picks up where it left off next time.
You can also go straight to stage 2, which then builds on the small network that comes with the project.

Once you have trained your own networks, `watch` plays those instead. `python main.py watch basics` plays the small
network. To start over, delete `model/latest.pth` and `model/best.pth` for stage 1, or `model/board.pth` for stage 2.

## Results

| Player | Average score | Median | Best score | Games |
|:--|--:|--:|--:|--:|
| [First version](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) of this project | 108 | | 191 | 100 |
| Hand-written rule, no learning | 343 | 349 | 609 | 32 |
| Small network (stage 1) | 413 | 420 | 587 | 32 |
| Same stage 2 training, but without seeing the board | 212 | 149 | 753 | 32 |
| **Board network (stage 2)** | **619** | **670** | **753** | 32 |

Every game was played to its end. You can repeat the tests of the rule and the two networks yourself:

```bash
python main.py test           # the board network, which takes several minutes
python main.py test basics    # the small network
python main.py test rule      # the hand-written rule
```

Add a number for more or fewer games, such as `python main.py test 100`. Once you have trained your own networks, this
tests those instead. Averages from 32 games still vary by chance, so a small difference between two players means little.

The hand-written rule takes the shortest safe way to the food, or a random safe move
if there is none. It gets the same safety check as the networks, so it shows how much of the score comes from that check.
The small network does a little better than the rule. Seeing the board is what makes the big difference: the same
training without the board does not help, and even makes the snake worse.

The board network is less even than its average suggests. It often gets close to filling the board, but now and then a
game still ends early.

### A training run of the small network

<img src="images/training.png" alt="Score of each game during training, rising from 0 to an average of about 400" width="850">

The first games to *finish* score almost nothing, because only the bad ones end early. Once the snake finds out what
food is worth, the average climbs to around 400. The program draws this graph live while it trains.

## What you see

<img src="images/late-game.png" alt="A late game: a long snake on the left, the decision panel on the right" width="850">

The snake's head is yellow, with eyes that look where it is going, and its tail is a green point. The body fades from
blue behind the head to green at the tail, so you can follow which way it runs.

The panel shows each decision as it is made: how likely the network is to go straight, right or left, what lies behind
each move, and why it chose the one it did. For the small network, it shows the reward it expects from each move instead. The three outlined squares are the options, and the
white one is the choice.

During training, the window shows the game for 20 seconds about every two minutes and runs at full speed in between.
Press <kbd>Space</kbd> to keep the game visible.

## How it works

A built-in safety check rules out moves that would trap the snake. Choosing among the rest is up to the networks, which
learn only from rewards:

| Event | Reward |
|:--|--:|
| Eats the food | +10 |
| Crashes | −10 |
| Anything else | 0 |

### Stage 1: the small network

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

### Stage 2: the board network

**What it sees.** The same 20 numbers, plus the whole board as pictures: the body, the head and tail, the food, and for
every cell how many steps it takes until the body has moved away. It looks at the board as a whole and at a close-up
around each cell it could move to.

**How it learns.** It does not start over. It learns a correction to the preferences of the small network, so its very
first game is as good as stage 1. It plays 64 games at once and is trained with
[PPO](https://arxiv.org/abs/1707.06347). It looks much further ahead than the small network, because a mistake with a
long snake can take hundreds of moves to show.

**How it practises the hard part.** A new game takes thousands of moves to get difficult. Nine out of ten practice games
therefore start from a saved position in the middle of an earlier game.

## Files

| File | Contents |
|:--|:--|
| `main.py` | The commands, and the small network's agent, training and watch mode |
| `board.py` | The board network, its training and its watch mode |
| `state.py` | The 20 numbers both networks receive |
| `evaluate.py` | The test command, which plays many complete games to measure a player |
| `model.py` | The small network and its learning step |
| `snake.py` | The game, the window and the look-ahead |
| `helper.py` | The live score graph |
| `model/pretrained.pth` | The trained small network from the results above |
| `model/pretrained_board.pth` | The trained board network from the results above |
| `model/model.pth` | The first version's network, which only works with [that version's code](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) |

The settings worth playing with are at the top of `main.py` and `board.py`: number of snakes, learning rate, exploration
and preview timing. The normal viewing speed is `SPEED` in `snake.py`.

## Ideas for next time

- Get rid of the early deaths that still drag the average down
- Fill the entire board, which would be 765 points

## Credits and license

This project started from Patrick Loeber's [snake-ai-pytorch](https://github.com/patrickloeber/snake-ai-pytorch)
tutorial, and the basic game and network still build on it.

Released under the [MIT License](LICENSE): use it however you like, as long as you keep the copyright notices.
