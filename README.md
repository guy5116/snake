<div align="center">

# 🐍 Snake that teaches itself to play

A small neural network learns the basics of Snake from scratch, then a second one that sees the whole board builds on it.<br>
The trained network that comes with the project took under an hour on a normal CPU, and averages **around 730 points** out of a possible 765.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Double DQN](https://img.shields.io/badge/Double_DQN-338CED)
![PPO](https://img.shields.io/badge/PPO-338CED)

<img src="images/gameplay.gif" alt="The snake playing, with a panel showing how it rates each move" width="850">

<sub>Four moments from one ordinary game, which ended at 749 points</sub>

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

A game takes about 45 minutes at normal speed. Press <kbd>→</kbd> to speed it up, step by step, to 16x and then
as fast as your computer can play, and <kbd>←</kbd> to slow it down again.

**Train your own from zero:**

```bash
python main.py          # stage 1: a small network learns the basics, about 15 minutes
python main.py board    # stage 2: the board network builds on it, about 45 minutes
```

Training saves itself every minute and when you close the window, and picks up where it left off next time.
You can also go straight to stage 2, which then builds on the small network that comes with the project.

Each time it starts, stage 2 first lets the small network play for several minutes, to collect positions to practise
from.

Once you have trained your own networks, `watch` plays those instead. `python main.py watch basics` plays the small
network. To start over, delete `model/latest.pth` and `model/best.pth` for stage 1, or `model/board.pth` for stage 2.

## Results

| Player | Average score | Median | Best | Worst | Games |
|:--|--:|--:|--:|--:|--:|
| [First version](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) of this project | 108 | | 191 | | 100 |
| Hand-written rule, no learning | 592 | 589 | 660 | 494 | 32 |
| Small network (stage 1) | 620 | 626 | 676 | 544 | 32 |
| **Board network (stage 2)** | **729** | **745** | **759** | **527** | 32 |

Every game was played to its end. You can repeat the tests of the rule and the two networks yourself:

```bash
python main.py test           # the board network, which can take 15 minutes
python main.py test basics    # the small network
python main.py test rule      # the hand-written rule
```

Add a number for more or fewer games, such as `python main.py test 100`. Once you have trained your own networks, this
tests those instead. Averages from 32 games still vary by chance, so a small difference between two players means little.

The hand-written rule takes the shortest safe way to the food, or a random safe move if there is none. It gets the same
safety check as the networks, so it shows how much of the score comes from that check: most of it. The small network
matches the rule. Only the board network, which sees the whole board, gets clearly past it.

Only a few games end in a crash. Most of them end because the snake runs out of time: a game also ends after 1,536 steps
without food, which is enough to visit every cell of the board twice. That happens to the rule and the small network when the board
is about 80% full, and to the board network usually with only some 20 pieces to go.

Both networks were trained before the last correction of the safety check, so training your own may give a somewhat
different result.

### A training run of the small network

<img src="images/training.png" alt="Score of each game during training, almost 0 for the first 27 games, then around 600 for most of the others" width="850">

The first games to *finish* score almost nothing, because only the bad ones end early. The good games run in the
background all the while, and take so long that each of the eight snakes finishes only about one in a quarter of an hour.
Those end at around 600. The program draws this graph live while it trains.

Every training turns out a little different. The network from this run averaged 533 points in 16 test games, and still
got stuck in a loop at the very start of one of them. A longer training may help.

## What you see

<img src="images/late-game.png" alt="A late game: a long snake on the left, the decision panel on the right" width="850">

The snake's head is yellow, with eyes that look where it is going, and its tail is a green point. The body fades from
violet behind the head to blue and then teal at the tail, and small arrows on it point towards the head, so you can
follow which way it runs. The yellow bar shows how much of the board is filled.

The panel shows each decision as it is made: how likely the network is to go straight, right or left, what lies behind
each move, and why it chose the one it did. For the small network, it shows the reward it expects from each move
instead. The three outlined squares on the board are the options, and the white one is the choice.

During training, the window shows the game for 20 seconds about every two minutes and runs at full speed in between.
Press <kbd>Space</kbd> to keep the game visible.

## How it thinks

<img src="images/decision.png" alt="One decision in three steps: the board, what the board network sees, and how likely each network is to pick each move" width="850">

This is a real moment from a game, picked because the two networks clearly disagree. That is rare: most of the time when
they prefer different moves, the small network was almost undecided.

<img src="images/focus.png" alt="The same board as a heat map: the body right behind the head glows brightest, the food hardly at all" width="850">

The same moment again. To find out what matters to the board network, each spot of the board was erased in turn. The
brighter a spot, the more that changed how strongly the network prefers its move. The body right behind the head matters
most. The food hardly glows, but the network is also told its direction separately.

To see more moments like this one, run:

```bash
python main.py explain
```

It plays for 45 seconds without a window, picks the moment where the networks disagree most clearly, and saves two such
images in the folder `explained`. Once you have trained your own board network, it explains that one instead.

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

**How it stays alive.** A snake that can reach its tail has a way out, because the tail keeps moving. Moves that would
cut it off are ruled out, unless nothing else is left. Eating needs extra care: the tail stays put for that one step, so
the snake must still be able to reach it from where the food was. What remains is bad luck, when new food lands right on
the only way out.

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
| `explain.py` | The explain command, which draws how the networks make a decision |
| `model.py` | The small network and its learning step |
| `snake.py` | The game and the look-ahead |
| `screen.py` | Everything you see in the game window |
| `helper.py` | The live score graph |
| `model/pretrained.pth` | The trained small network from the results above |
| `model/pretrained_board.pth` | The trained board network from the results above |
| `model/model.pth` | The first version's network, which only works with [that version's code](https://github.com/guy5116/snake/tree/4c9cd4b1776b0315aad2c42c7ee8a4e2a8b63e28) |

The settings worth playing with are at the top of `main.py` and `board.py`: number of snakes, learning rate, exploration
and preview timing. The normal viewing speed is `SPEED` in `snake.py`, and the colors are at the top of `screen.py`.

## Ideas for next time

- Find the last few pieces of food before the time runs out, and so fill the entire board, which would be 765 points

## Credits and license

This project started from Patrick Loeber's [snake-ai-pytorch](https://github.com/patrickloeber/snake-ai-pytorch)
tutorial, and the basic game and network still build on it.

Released under the [MIT License](LICENSE): use it however you like, as long as you keep the copyright notices.
