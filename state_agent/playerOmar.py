import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
from collections import namedtuple, deque

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class NeuralNetwork(nn.Module):
    def __init__(self, input_size, output_size):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class Team:
    agent_type = 'state'

    #updated to add spsilon_stem and decay_frequency
    def __init__(self, input_size=8, output_size=5, memory_size=10000,
                 batch_size=128, gamma=0.999,
                 epsilon_start=1.0, epsilon_end=0.05,
                 epsilon_decay=200, epsilon_step=0.01, decay_frequency=1000):
        #print("Initializing Team...")
        self.model = NeuralNetwork(input_size=input_size, output_size=output_size)
        self.target_model = NeuralNetwork(input_size=input_size, output_size=output_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = optim.Adam(self.model.parameters())
        self.memory = ReplayMemory(memory_size)
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.num_actions = output_size
        self.steps_done = 0
        #initialize epsilon_step and decay_frequency
        self.epsilon_step = epsilon_step
        self.decay_frequency = decay_frequency
        
        self.model = torch.jit.script(self.model)  # Ensuring the model is converted to TorchScript
        #print("Team initialized successfully.")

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

    '''
    def select_action(self, state):
      sample = random.random()
      eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                      math.exp(-1. * self.steps_done / self.epsilon_decay)
      self.steps_done += 1
      if sample > eps_threshold:
          with torch.no_grad():
              return self.model(state).max(0)[1].view(1, 1)
      else:
          return torch.tensor([[random.randrange(self.num_actions)]], dtype=torch.long)
    '''

    def select_action(self, state):
        sample = random.random()
        # Add a new attribute self.epsilon_step to represent the fixed amount of decay
        # Add a new attribute self.decay_frequency to represent the number of steps after which epsilon is decayed
        if self.steps_done % self.decay_frequency == 0 and self.steps_done > 0:
            self.epsilon_start = max(self.epsilon_end, self.epsilon_start - self.epsilon_step)
        self.steps_done += 1
        if sample > self.epsilon_start:
            with torch.no_grad():
                return self.model(state).max(0)[1].view(1, 1)
        else:
            return torch.tensor([[random.randrange(self.num_actions)]], dtype=torch.long)
          
    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), dtype=torch.bool)
        non_final_next_states = torch.stack([s for s in batch.next_state if s is not None])

        state_batch = torch.stack(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        state_action_values = self.model(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(self.batch_size)
        next_state_values[non_final_mask] = self.target_model(non_final_next_states).max(1)[0].detach()

        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        loss = F.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))
        self.optimizer.zero_grad()
        loss.backward()
        
    def act(self, player_state, opponent_state, soccer_state):     
       #print("Acting based on current game state...")
       actions = []

       try:
           for idx, state in enumerate(player_state):
               # Extract necessary state components
               state_tensor = self.normalize_state(state, opponent_state[idx], soccer_state)
               action = self.select_action(state_tensor)
               action_dict = self.tensor_to_action(action)
               actions.append(action_dict)

       except Exception as e:
           print(f"Exception during action processing: {e}")

       #print(f"Actions decided: {actions}")
       return actions
       #return [dict(acceleration=1, steer=0)] * self.num_players

    

    def normalize_state(self, player_state, opponent_state, soccer_state):
        # Placeholder for normalization logic, adapt as needed
        return torch.tensor([
            player_state['kart']['location'][0], player_state['kart']['location'][1],
            player_state['kart']['velocity'][0], player_state['kart']['velocity'][1],
            opponent_state['kart']['location'][0], opponent_state['kart']['location'][1],
            soccer_state['ball']['location'][0], soccer_state['ball']['location'][1]
        ], dtype=torch.float32)

    
    def tensor_to_action(self, tensor):
      #print("Converting tensor to action...")
      tensor = tensor.detach().cpu().numpy()
      action = {
          'acceleration': float(tensor[0][0]),
          'steer': float(tensor[0][0]),
          'brake': bool(tensor[0][0] > 0.5)
      }
      #print(f"Action generated: {action}")
      return action
    