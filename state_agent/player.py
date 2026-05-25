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

class DuelingDQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 256)

        # Value stream layers
        self.value_fc2 = nn.Linear(256, 64)
        self.value_fc3 = nn.Linear(64, 32)
        self.value_fc4 = nn.Linear(32, 1)  # Outputs a single value

        # Advantage stream layers
        self.advantage_fc2 = nn.Linear(256, 128)
        self.advantage_fc3 = nn.Linear(128, 64)
        self.advantage_fc4 = nn.Linear(64, output_size)  # Directly outputs values for each action

    def forward(self, x):
        x = F.relu(self.fc1(x))

        value_stream = F.relu(self.value_fc2(x))
        value_stream = F.relu(self.value_fc3(value_stream))
        value = self.value_fc4(value_stream)

        advantage_stream = F.relu(self.advantage_fc2(x))
        advantage_stream = F.relu(self.advantage_fc3(advantage_stream))
        advantage = self.advantage_fc4(advantage_stream)

        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values
class Team:
    agent_type = 'state'

    def __init__(self, input_size=8, output_size=3, memory_size=10000,
                 batch_size=128, gamma=0.999,
                 epsilon_start=.5, epsilon_end=0.01,
                 epsilon_decay=600):
#        #print("Initializing Team...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DuelingDQN(input_size=input_size, output_size=output_size).to(self.device)
        self.model = torch.jit.script(self.model)  # Convert model to TorchScript immediately after initialization
        self.target_model = DuelingDQN(input_size=input_size, output_size=output_size).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        #self.optimizer = optim.Adam(self.model.parameters())
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001)
        self.memory = ReplayMemory(memory_size)
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.num_actions = output_size
        self.steps_done = 0
#        #print("Team initialized successfully on", self.device)

    def new_match(self, team: int, num_players: int) -> list:
      #print(f"Starting new match with team {team} and {num_players} players.")
      return ['tux'] * num_players  # Example: returning the same kart for simplicity

    def select_action(self, state):
      state = state.to(self.device)  # Ensure the state tensor is on the correct device
      sample = random.random()
      eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                      math.exp(-1. * self.steps_done / self.epsilon_decay)
      self.steps_done += 1

      if sample > eps_threshold:
          with torch.no_grad():
              output = self.model(state.unsqueeze(0))  # Add a batch dimension to the state tensor
              action = output.argmax(1)  # Directly select the action with the highest value
              #print("Action probabilities:", F.softmax(output, dim=1))
              #print("Action selected:", action)
      else:
          action = torch.tensor([random.randrange(self.num_actions)], device=self.device)  # Random action as a tensor of shape [1]
      return action

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), dtype=torch.bool, device=self.device)
        non_final_next_states = torch.stack([s for s in batch.next_state if s is not None]).to(self.device)

        state_batch = torch.stack(batch.state).to(self.device)
        action_batch = torch.cat(batch.action).to(self.device)
        reward_batch = torch.cat(batch.reward).to(self.device)

        state_action_values = self.model(state_batch).gather(1, action_batch.unsqueeze(1))

        next_state_values = torch.zeros(self.batch_size, device=self.device)
        next_state_values[non_final_mask] = self.target_model(non_final_next_states).max(1)[0].detach()

        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        loss = F.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))

        # Entropy regularization
        probs = F.softmax(state_action_values, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1).mean()
        loss -= 0.01 * entropy

        self.optimizer.zero_grad()
        loss.backward()

    def apply_action(self, action, player_state):
        # Example action application logic
        if action['acceleration'] > 0:
            player_state['speed'] += action['acceleration']  # Accelerate
        elif action['brake']:
            player_state['speed'] -= 1  # Deceleration logic

        player_state['direction'] += action['steer']  # Change direction
        player_state['braking'] = action['brake']  # Set braking status

    def act(self, player_state, opponent_state, soccer_state):
        #print("Acting based on current game state...")
        #print("Player State:", player_state)
        #print("Opponent State:", opponent_state)
        #print("Soccer State:", soccer_state)
        actions = []

        try:
            for idx, state in enumerate(player_state):
                # Check if 'kart' and 'location' keys exist in both player and opponent state
                if 'kart' in state and 'location' in state['kart'] and 'kart' in opponent_state[idx] and 'location' in opponent_state[idx]['kart']:
                    player_location = state['kart']['location']
                    opponent_location = opponent_state[idx]['kart']['location']
                    #print(f"Player {idx} location: {player_location}")
                    #print(f"Opponent {idx} location: {opponent_location}")

                    # Normalize the current state
                    state_tensor = self.normalize_state(state, opponent_state[idx], soccer_state).to(self.device)

                    # Check strategic conditions
                    if self.is_attacking(state, opponent_state[idx], soccer_state):
                        action_dict = self.attack_action()
                    elif self.is_defending(state, opponent_state[idx], soccer_state):
                        action_dict = self.defend_action()
                    elif self.is_scoring(state, opponent_state[idx], soccer_state):
                        action_dict = self.score_action()
                    elif self.is_finding_goal(state, opponent_state[idx], soccer_state):
                        action_dict = self.find_goal_action()
                    elif self.is_tracking_ball(state, opponent_state[idx], soccer_state):
                        action_dict = self.default_action()  # Assuming you want some default during ball tracking
                    else:
                        action_dict = self.default_action()

                    actions.append(action_dict)
                else:
                    # Handle missing 'kart' or 'location'
                    #print(f"Missing 'kart' or 'location' for player or opponent at index {idx}")
                    actions.append(self.default_action())  # Assuming default action on missing data

        except Exception as e:
            print(f"Exception during action processing: {e}")

        #print(f"Actions decided: {actions}")
        return actions
    def normalize_state(self, player_state, opponent_state, soccer_state):
      # Normalize positions and velocities to a similar range (-1 to 1 or 0 to 1)
      player_location = player_state['kart']['location']
      player_velocity = player_state['kart']['velocity']
      opponent_location = opponent_state['kart']['location']
      opponent_velocity = opponent_state['kart']['velocity']
      ball_location = soccer_state['ball']['location']

      # Define the normalization ranges for each component
      location_range = max(max(player_location), max(opponent_location), max(ball_location), 0.001)  # Adding small epsilon
      velocity_range = max(max(player_velocity), max(opponent_velocity), 0.001)  # Adding small epsilon

      # Normalize each component
      normalized_player_location = [coord / location_range for coord in player_location]
      normalized_player_velocity = [vel / velocity_range for vel in player_velocity]
      normalized_opponent_location = [coord / location_range for coord in opponent_location]
      normalized_opponent_velocity = [vel / velocity_range for vel in opponent_velocity]
      normalized_ball_location = [coord / location_range for coord in ball_location]

      # Return the normalized state as a tensor
      return torch.tensor(
          normalized_player_location + normalized_player_velocity +
          normalized_opponent_location + normalized_opponent_velocity +
          normalized_ball_location[:2],  # Adjusted to include only x and y coordinates of the ball
          dtype=torch.float32
      )

    def tensor_to_action(self, action_tensor):
      #print("Converting tensor to action...")
      # Map tensor to actual action values:
      action_dict = {
          'acceleration': 1.0 if action_tensor.item() == 0 else 1.0,
          'steer': 0.0 if action_tensor.item() == 1 else 0.5,
          'brake': True if action_tensor.item() == 2 else False
      }
      #print(f"Action generated: {action_dict}")
      return action_dict

    def is_attacking(self, player_state, opponent_state, soccer_state):
      try:
          #print("Checking if attacking...")
          player_location = player_state['kart'].get('location', [0, 0, 0])
          opponent_location = opponent_state['kart'].get('location', [0, 0, 0])
          goal_line = soccer_state.get('goal_line', [[0, 0, 0], [0, 0, 0]])

          # Check if the player is closer to the opponent's goal than the opponent itself
          player_distance_to_goal = abs(player_location[0] - goal_line[1][0][0])
          opponent_distance_to_goal = abs(opponent_location[0] - goal_line[1][0][0])

          return player_distance_to_goal < opponent_distance_to_goal
      except Exception as e:
          print(f"Error in is_attacking: {e}")
          return False

    def is_defending(self, player_state, opponent_state, soccer_state):
        try:
            #print("Checking if defending...")
            player_location = player_state['kart'].get('location', [0, 0, 0])
            opponent_location = opponent_state['kart'].get('location', [0, 0, 0])
            own_goal = soccer_state.get('goal_line', [[0, 0, 0], [0, 0, 0]])[0]

            # Check if the player is closer to their own goal than the opponent
            player_distance_to_goal = abs(player_location[0] - own_goal[0][0])
            opponent_distance_to_goal = abs(opponent_location[0] - own_goal[0][0])

            return player_distance_to_goal < opponent_distance_to_goal
        except Exception as e:
            print(f"Error in is_defending: {e}")
            return False

    def is_scoring(self, player_state, opponent_state, soccer_state):
        try:
            #print("Checking if scoring...")
            player_location = player_state['kart'].get('location', [0, 0, 0])
            ball_location = soccer_state['ball'].get('location', [0, 0, 0])
            goal_line = soccer_state.get('goal_line', [[0, 0, 0], [0, 0, 0]])

            # Check if the player is close to the opponent's goal and has control of the ball
            player_distance_to_goal = abs(player_location[0] - goal_line[1][0][0])
            ball_distance_to_goal = abs(ball_location[0] - goal_line[1][0][0])

            return player_distance_to_goal < 5 and ball_distance_to_goal < 5
        except Exception as e:
            print(f"Error in is_scoring: {e}")
            return False

    def is_finding_goal(self, player_state, opponent_state, soccer_state):
        try:
            #print("Checking if finding goal...")
            player_location = player_state['kart'].get('location', [0, 0, 0])
            goal_line = soccer_state.get('goal_line', [[0, 0, 0], [0, 0, 0]])

            # Check if the player is closer to the opponent's goal than their own goal
            player_distance_to_opponent_goal = abs(player_location[0] - goal_line[1][0][0])
            player_distance_to_own_goal = abs(player_location[0] - goal_line[0][0][0])

            return player_distance_to_opponent_goal < player_distance_to_own_goal
        except Exception as e:
            print(f"Error in is_finding_goal: {e}")
            return False

    def is_tracking_ball(self, player_state, opponent_state, soccer_state):
        try:
            #print("Checking if tracking ball...")
            player_location = player_state['kart'].get('location', [0, 0, 0])
            ball_location = soccer_state['ball'].get('location', [0, 0, 0])

            # Check if the player is close to the ball
            distance_to_ball = math.sqrt((player_location[0] - ball_location[0]) ** 2 + (player_location[1] - ball_location[1]) ** 2)

            return distance_to_ball < 10
        except Exception as e:
            print(f"Error in is_tracking_ball: {e}")
            return False
    def default_action(self):
        # Implement your default action when no specific behavior is triggered
        return {'acceleration': 1.0, 'steer': 0.0, 'brake': False}

    def attack_action(self):
        # Implement your action for attacking behavior
        #return {'acceleration': 1.0, 'steer': 0.5, 'brake': False}
        return {'acceleration': 1.0, 'steer': 0.0, 'brake': False}


    def defend_action(self):
        # Implement your action for defending behavior
        #return {'acceleration': 1.0, 'steer': -0.5, 'brake': False}
        return {'acceleration': 1.0, 'steer': 0.0, 'brake': False}


    def score_action(self):
        # Implement your action for scoring behavior
        #return {'acceleration': 1.0, 'steer': 0.5, 'brake': False}
        return {'acceleration': 1.0, 'steer': 0.0, 'brake': False}


    def find_goal_action(self):
        # Implement your action for finding the goal behavior
        #return {'acceleration': 1.0, 'steer': 0.5, 'brake': False}
        return {'acceleration': 1.0, 'steer': 0.0, 'brake': False}
