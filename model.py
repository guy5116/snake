import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class Linear_QNet(nn.Module):
    def __init__(
        self, input_size, hidden_size, output_size
    ):  # building the input, hidden and output layer
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):  # this is a feed-forward neural net
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x


class QTrainer:
    """Double DQN with a target network, trained on batches."""

    def __init__(self, model, lr, gamma, target_rate=0.01):
        self.gamma = gamma
        self.model = model
        # a slowly following copy of the model provides the targets, so the
        # network is not chasing its own moving predictions
        self.target_model = copy.deepcopy(model)
        self.target_rate = target_rate  # share of the gap closed at every step
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()  # Huber: less sensitive to outliers than MSE

    def train_step(self, state, action, reward, next_state, done, next_allowed):
        """numpy arrays: state/next_state (n, features); action (n,) indices;
        reward, done (n,); next_allowed (n, 3), the moves the agent may pick next"""
        state = torch.as_tensor(state, dtype=torch.float)
        next_state = torch.as_tensor(next_state, dtype=torch.float)
        action = torch.as_tensor(action, dtype=torch.long)
        reward = torch.as_tensor(reward, dtype=torch.float)
        done = torch.as_tensor(done, dtype=torch.float)
        next_allowed = torch.as_tensor(next_allowed, dtype=torch.bool)

        # Q of the action that was actually taken
        pred = self.model(state).gather(1, action.unsqueeze(1)).squeeze(1)

        # target = r + gamma * Q_target(next, argmax_a Q(next, a)), 0 after game over;
        # a only ranges over the moves the agent would really consider
        with torch.no_grad():
            next_q = self.model(next_state).masked_fill(~next_allowed, float("-inf"))
            best = next_q.argmax(1, keepdim=True)
            next_q = self.target_model(next_state).gather(1, best).squeeze(1)
            target = reward + self.gamma * next_q * (1 - done)

        loss = self.criterion(pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10)
        self.optimizer.step()

        with torch.no_grad():
            for slow, fast in zip(self.target_model.parameters(), self.model.parameters()):
                slow.lerp_(fast, self.target_rate)
