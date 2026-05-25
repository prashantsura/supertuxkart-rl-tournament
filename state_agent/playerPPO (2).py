import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
from collections import namedtuple, deque

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ActorNetwork(nn.Module):
    def __init__(self, input_size, output_size):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)
class Team:
    agent_type = 'state'

    def __init__(self, input_size=8, output_size=3, memory_size=10000,
                 batch_size=128, gamma=0.999, clip_epsilon=0.2):
        # Other initialization code...
        self.steps_done = 0  # Initialize steps_done
        self.actor = ActorNetwork(input_size=input_size, output_size=output_size)

    def select_action(self, state):
        with torch.no_grad():
            action_probs = self.actor(state)
            action = torch.multinomial(action_probs, 1)
            return action#.item()  # Return action index instead of tensor

    def new_match(self, team: int, num_players: int) -> list:
        
        """
        Prepare for a new match by resetting the game state, initializing variables, clearing memory,
        and performing additional setup necessary for the agent to start a new match.

        :param team: An identifier for the team.
        :param num_players: The number of players in the team.
        :return: A list of kart identifiers for each player.
        """
        
        #print(f"Starting new match with team {team} and {num_players} players.")
        
        self.team = team
        self.num_players = num_players
        self.current_match_steps = 0

    def act(self, player_state, opponent_state, soccer_state):
        actions = []
        
        try:
            for idx, state in enumerate(player_state):
                state_tensor = self.normalize_state(state, opponent_state[idx], soccer_state)
                #action = self.select_action(state_tensor)
                action = self.select_action(state, opponent_state[idx], soccer_state)
                action_dict = self.tensor_to_action(action)
                actions.append(action_dict)

        except Exception as e:
            print(f"Exception during action processing: {e}")

        return actions

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.stack([s for s in batch.state if s is not None])
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        next_state_batch = torch.stack([s for s in batch.next_state if s is not None])

        # Compute current value estimates
        current_values = self.critic(state_batch)
        # Compute future value estimates
        future_values = self.critic(next_state_batch).detach()
        # Compute advantages
        advantages = reward_batch + self.gamma * future_values - current_values.squeeze()
        # Compute log probabilities
        log_probs = torch.log(self.actor(state_batch).gather(1, action_batch.unsqueeze(1)))
        # Compute policy loss
        policy_loss = -log_probs * advantages.detach()
        # Compute value loss
        value_loss = advantages.pow(2)
        # Compute PPO loss
        loss = (policy_loss + value_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def normalize_state(self, player_state, opponent_state, soccer_state):
        # Placeholder for normalization logic, adapt as needed
        return torch.tensor([
            player_state['kart']['location'][0] / 100, player_state['kart']['location'][1] / 100,
            player_state['kart']['velocity'][0] / 10, player_state['kart']['velocity'][1] / 10,
            opponent_state['kart']['location'][0] / 100, opponent_state['kart']['location'][1] / 100,
            soccer_state['ball']['location'][0] / 100, soccer_state['ball']['location'][1] / 100
        ], dtype=torch.float32)

    def tensor_to_action(self, tensor):
        tensor = tensor.detach().cpu().numpy()
        action = {
            'acceleration': float(tensor[0] / 2),
            'steer': float(tensor[1]),
            'brake': bool(tensor[2] > 0.5)
        }
        return action
