from os import path 
import numpy as np
import torch 

def limit_period(angle):
    # turn angle into -1 to 1 
    return angle - torch.floor(angle / 2 + 0.5) * 2


def extract_features(pstate, soccer_state, opponent_state, team_id):
    # features of ego-vehicle
    kart_front = torch.tensor(pstate['kart']['front'], dtype=torch.float32)[[0, 2]]
    kart_center = torch.tensor(pstate['kart']['location'], dtype=torch.float32)[[0, 2]]
    kart_direction = (kart_front-kart_center) / torch.norm(kart_front-kart_center)
    kart_angle = torch.atan2(kart_direction[1], kart_direction[0])

    # features of soccer 
    puck_center = torch.tensor(soccer_state['ball']['location'], dtype=torch.float32)[[0, 2]]
    kart_to_puck_direction = (puck_center - kart_center) / torch.norm(puck_center-kart_center)
    kart_to_puck_angle = torch.atan2(kart_to_puck_direction[1], kart_to_puck_direction[0]) 

    kart_to_puck_angle_difference = limit_period((kart_angle - kart_to_puck_angle)/np.pi)

    # features of opponents 
    opponent_center0 = torch.tensor(opponent_state[0]['kart']['location'], dtype=torch.float32)[[0, 2]]
    opponent_center1 = torch.tensor(opponent_state[1]['kart']['location'], dtype=torch.float32)[[0, 2]]

    kart_to_opponent0 = (opponent_center0 - kart_center) / torch.norm(opponent_center0-kart_center)
    kart_to_opponent1 = (opponent_center1 - kart_center) / torch.norm(opponent_center1-kart_center)

    kart_to_opponent0_angle = torch.atan2(kart_to_opponent0[1], kart_to_opponent0[0]) 
    kart_to_opponent1_angle = torch.atan2(kart_to_opponent1[1], kart_to_opponent1[0]) 

    kart_to_opponent0_angle_difference = limit_period((kart_angle - kart_to_opponent0_angle)/np.pi)
    kart_to_opponent1_angle_difference = limit_period((kart_angle - kart_to_opponent1_angle)/np.pi)

    # features of score-line 
    goal_line_center = torch.tensor(soccer_state['goal_line'][team_id], dtype=torch.float32)[:, [0, 2]].mean(dim=0)

    puck_to_goal_line = (goal_line_center-puck_center) / torch.norm(goal_line_center-puck_center)
    puck_to_goal_line_angle = torch.atan2(puck_to_goal_line[1], puck_to_goal_line[0]) 
    kart_to_goal_line_angle_difference = limit_period((kart_angle - puck_to_goal_line_angle)/np.pi)

    features = torch.tensor([kart_center[0], kart_center[1], kart_angle, kart_to_puck_angle, opponent_center0[0],
        opponent_center0[1], opponent_center1[0], opponent_center1[1], kart_to_opponent0_angle, kart_to_opponent1_angle, 
        goal_line_center[0], goal_line_center[1], puck_to_goal_line_angle, kart_to_puck_angle_difference, 
        kart_to_opponent0_angle_difference, kart_to_opponent1_angle_difference, 
        kart_to_goal_line_angle_difference], dtype=torch.float32)

    return features


def extract_features_for_writing(pstate, soccer_state):
    # features of ego-vehicle
    kart_front = torch.tensor(pstate['kart']['front'], dtype=torch.float32)[[0, 2]] # list of [x, y, z]
    kart_center = torch.tensor(pstate['kart']['location'], dtype=torch.float32)[[0, 2]] # list of [x, y, z]
    kart_direction = (kart_front-kart_center) / torch.norm(kart_front-kart_center) # calculated value
    kart_angle = torch.atan2(kart_direction[1], kart_direction[0]) # uses x, y to find
    kart_size = torch.tensor(pstate['kart']['size'], dtype=torch.float32)
    kart_velocity = torch.tensor(pstate['kart']['velocity'], dtype=torch.float32)[[0, 2]]
    # features of vehicle camera
    camera_aspect = torch.tensor(pstate['camera']['aspect'], dtype=torch.float32) #float aspect ratio
    camera_fov = torch.tensor(pstate['camera']['fov'], dtype=torch.float32) #float field of view
    camera_mode = torch.tensor(pstate['camera']['mode'], dtype=torch.float32) #mode, probably NORMAL (0)
    # Flatten or reshape matrices
    camera_projection = pstate['camera']['projection'].T # float 4x4 projection matrix
    camera_view = pstate['camera']['view'].T # float 4x4 view matrix
    # soccer_state
    ball_world_loc = np.array(soccer_state['ball']['location']).T
    p = camera_projection @ camera_view @ np.array(list(ball_world_loc) + [1])
    ball_screen_loc = np.clip(np.array([p[0] / p[-1], -p[1] / p[-1]]), -1, 1)

    # camera_projection_flat = camera_projection.view(-1)
    # camera_view_flat = camera_view.view(-1)

    # Creating a list of all features
    features = [ball_screen_loc]

    # Converting list to tensor
    x, y = ball_screen_loc
    if x == 1 or y == 1 or x == -1 or y == -1:
        return [1, x, y]
    else:
        return [0, x, y]

    # return features_tensor


class Team:
    agent_type = 'state'

    def __init__(self):
        """
          TODO: Load your agent here. Load network parameters, and other parts of our model
          We will call this function with default arguments only
        """
        self.team = None
        self.num_players = None
        self.model0 = torch.jit.load(path.join(path.dirname(path.abspath(__file__)), 'yoshua_agent0.pt'))
        self.model1 = torch.jit.load(path.join(path.dirname(path.abspath(__file__)), 'yoshua_agent1.pt'))

    def new_match(self, team: int, num_players: int) -> list:
        """
        Let's start a new match. You're playing on a `team` with `num_players` and have the option of choosing your kart
        type (name) for each player.
        :param team: What team are you playing on RED=0 or BLUE=1
        :param num_players: How many players are there on your team
        :return: A list of kart names. Choose from 'adiumy', 'amanda', 'beastie', 'emule', 'gavroche', 'gnu', 'hexley',
                 'kiki', 'konqi', 'nolok', 'pidgin', 'puffy', 'sara_the_racer', 'sara_the_wizard', 'suzanne', 'tux',
                 'wilber', 'xue'. Default: 'tux'
        """
        """
           TODO: feel free to edit or delete any of the code below
        """
        self.team, self.num_players = team, num_players
        return ['tux'] * num_players

    def act(self, player_state, opponent_state, soccer_state):
        """
        This function is called once per timestep. You're given a list of player_states and images.

        DO NOT CALL any pystk functions here. It will crash your program on your grader.

        :param player_state: list[dict] describing the state of the players of this team. The state closely follows
                             the pystk.Player object <https://pystk.readthedocs.io/en/latest/state.html#pystk.Player>.
                             You can ignore the camera here.
                             kart:  Information about the kart itself
                               - front:     float3 vector pointing to the front of the kart
                               - location:  float3 location of the kart
                               - rotation:  float4 (quaternion) describing the orientation of kart (use front instead)
                               - size:      float3 dimensions of the kart
                               - velocity:  float3 velocity of the kart in 3D

        :param opponent_state: same as player_state just for other team

        :param soccer_state: dict  Mostly used to obtain the puck location
                             ball:  Puck information
                               - location: float3 world location of the puck

        :return: dict  The action to be taken as a dictionary. For example `dict(acceleration=1, steer=0.25)`.
                 acceleration: float 0..1
                 brake:        bool Brake will reverse if you do not accelerate (good for backing up)
                 drift:        bool (optional. unless you want to turn faster)
                 fire:         bool (optional. you can hit the puck with a projectile)
                 nitro:        bool (optional)
                 rescue:       bool (optional. no clue where you will end up though.)
                 steer:        float -1..1 steering angle
        """
        # TODO: Change me. I'm just cruising straight
        actions = []
        for player_id, pstate in enumerate(player_state):
            features = extract_features(pstate, soccer_state, opponent_state, self.team)
            if player_id % 2 == 0:
                acceleration, steer, brake = self.model0(features)
            else:
                acceleration, steer, brake = self.model1(features)
            actions.append(dict(acceleration=acceleration, steer=steer, brake=brake))
        return actions
    def act_write(self, player_state, player_image, soccer_state):
        """
        This function is called once per timestep. You're given a list of player_states and images.

        DO NOT CALL any pystk functions here. It will crash your program on your grader.

        :param player_state: list[dict] describing the state of the players of this team. The state closely follows
                             the pystk.Player object <https://pystk.readthedocs.io/en/latest/state.html#pystk.Player>.
                             See HW5 for some inspiration on how to use the camera information.
                             camera:  Camera info for each player
                               - aspect:     Aspect ratio
                               - fov:        Field of view of the camera
                               - mode:       Most likely NORMAL (0)
                               - projection: float 4x4 projection matrix
                               - view:       float 4x4 view matrix
                             kart:  Information about the kart itself
                               - front:     float3 vector pointing to the front of the kart
                               - location:  float3 location of the kart
                               - rotation:  float4 (quaternion) describing the orientation of kart (use front instead)
                               - size:      float3 dimensions of the kart
                               - velocity:  float3 velocity of the kart in 3D

        :param player_image: list[np.array] showing the rendered image from the viewpoint of each kart. Use
                             player_state[i]['camera']['view'] and player_state[i]['camera']['projection'] to find out
                             from where the image was taken.

        :return: dict  The action to be taken as a dictionary. For example `dict(acceleration=1, steer=0.25)`.
                 acceleration: float 0..1
                 brake:        bool Brake will reverse if you do not accelerate (good for backing up)
                 drift:        bool (optional. unless you want to turn faster)
                 fire:         bool (optional. you can hit the puck with a projectile)
                 nitro:        bool (optional)
                 rescue:       bool (optional. no clue where you will end up though.)
                 steer:        float -1..1 steering angle
        """
        # TODO: Change me. I'm just cruising straight

        actions = []
        data_to_write = []
        for player_id, pstate in enumerate(player_state):
            features = extract_features_for_writing(pstate, soccer_state)
            if player_id == 0:
                strx = '0_0'
            else:
                strx = '0_304'
            filename = f"frame_{strx}_num.png"
            print(filename)
            print(features)
            data_to_write.append([filename, features[0], features[1], features[2]])
            #acceleration, steer, brake = self.model(features)
            #actions.append(dict(acceleration=acceleration, steer=steer, brake=brake))

        #return actions
        #return [dict(acceleration=0.1, steer=0)] * self.num_players
        return data_to_write
