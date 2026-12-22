import copy
import os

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

    def save(self, file_name="model.pth"):  # saving the model
        model_folder_path = "./model"
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class QTrainer:
    """Double DQN with a target network, trained on batches."""

    def __init__(self, model, lr, gamma, target_sync=500):
        self.gamma = gamma
        self.model = model
        # a frozen copy of the model provides the targets, so the network is
        # not chasing its own moving predictions
        self.target_model = copy.deepcopy(model)
        self.target_sync = target_sync  # copy model -> target every N steps
        self.steps = 0
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()  # Huber: less sensitive to outliers than MSE

    def train_step(self, state, action, reward, next_state, done):
        """numpy arrays: state/next_state (n, features); action (n,) indices; reward, done (n,)"""
        state = torch.as_tensor(state, dtype=torch.float)
        next_state = torch.as_tensor(next_state, dtype=torch.float)
        action = torch.as_tensor(action, dtype=torch.long)
        reward = torch.as_tensor(reward, dtype=torch.float)
        done = torch.as_tensor(done, dtype=torch.float)

        # Q of the action that was actually taken
        pred = self.model(state).gather(1, action.unsqueeze(1)).squeeze(1)

        # target = r + gamma * Q_target(next, argmax_a Q(next, a)), 0 after game over
        with torch.no_grad():
            best = self.model(next_state).argmax(1, keepdim=True)
            next_q = self.target_model(next_state).gather(1, best).squeeze(1)
            target = reward + self.gamma * next_q * (1 - done)

        loss = self.criterion(pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10)
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.target_sync == 0:
            self.target_model.load_state_dict(self.model.state_dict())
