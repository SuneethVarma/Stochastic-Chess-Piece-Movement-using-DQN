import chess
import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim


# =====================================
# Deep Q Network
# =====================================
class DQNNetwork(nn.Module):

    def __init__(self):
        super(DQNNetwork, self).__init__()

        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 128)

        # 4672 ≈ upper bound of possible chess moves
        self.fc3 = nn.Linear(128, 4672)

    def forward(self, x):

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))

        return self.fc3(x)


# =====================================
# Replay Buffer
# =====================================
class ReplayBuffer:

    def __init__(self, capacity):

        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):

        self.buffer.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size):

        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return states, actions, rewards, next_states, dones

    def __len__(self):

        return len(self.buffer)


# =====================================
# Deep Q Learning Agent
# =====================================
class DQN:

    def __init__(self, lr=0.001, gamma=0.99):

        self.gamma = gamma

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.batch_size = 64

        self.model = DQNNetwork()
        self.target_model = DQNNetwork()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(10000)

        self.update_target_network()

    # -------------------------------
    # Copy weights to target network
    # -------------------------------
    def update_target_network(self):

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    # -------------------------------
    # Action Selection
    # -------------------------------
    def select_action(self, state, board):

        # Exploration
        if random.random() < self.epsilon:

            move = random.choice(list(board.legal_moves))

            return move, None

        # Exploitation
        with torch.no_grad():

            state_tensor = torch.tensor(
                state,
                dtype=torch.float32
            ).unsqueeze(0)

            q_values = self.model(state_tensor)

            action_index = q_values.argmax().item()

            # move mapping not implemented yet
            return None, action_index

    # -------------------------------
    # Training Step
    # -------------------------------
    def train(self):

        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.int64)

        rewards = torch.tensor(rewards, dtype=torch.float32)

        next_states = torch.tensor(next_states, dtype=torch.float32)

        dones = torch.tensor(dones, dtype=torch.float32)

        q_values = self.model(states).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        next_q_values = self.target_model(next_states).max(1)[0]

        target_q_values = rewards + \
            (1 - dones) * self.gamma * next_q_values

        loss = nn.MSELoss()(
            q_values,
            target_q_values.detach()
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        if self.epsilon > self.epsilon_min:

            self.epsilon *= self.epsilon_decay


# =====================================
# Board Encoding
# =====================================
def board_to_array(board):

    board_array = np.zeros(64)

    for square, piece in board.piece_map().items():

        value = piece.piece_type

        if piece.color == chess.BLACK:
            value *= -1

        board_array[square] = value

    return board_array