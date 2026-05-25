
import numpy as np

class Team:
    agent_type = 'image'

    def __init__(self):
        """
          TODO: Load your agent here. Load network parameters, and other parts of our model
          We will call this function with default arguments only
        """
        self.team = None
        self.num_players = None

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
        return ['tux','kiki']

    def act(self, player_state, player_image):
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
        from os import path
        import torch
        from .models_t import Detector
        model = Detector()
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        model.load_state_dict(torch.load(path.join(path.dirname(path.abspath(__file__)), 'p1.th')))
        player_image = torch.Tensor(player_image)

        player_image = torch.permute(player_image,(0,3,2,1))
        #print(player_image.shape)
        player_image1, player_image2 = torch.vsplit(player_image, 2)
        #player_image1.to(device)
        #player_image1 = player_image1.squeeze(0)
        #model.to(device)
        model.eval()
        #pt = torch.zeros.(torch.tensor.size(player_image))
        #pt = model.forward(player_image1)
        #print(player_state[0]['kart']['location'])
        pt= model.detect(player_image1)
        pt_score = pt[0][0]
        pt_x = float(pt[0][1])
        pt_y = float(pt[0][2])
        #print(pt_x, pt_y)
        drift_1= False
        brake_1=False
        acceleration_1 = 0.1
        steer_1 =0
        #print(player_image1.shape[3], player_image1.shape[2])

        pt_x_scaled = (pt_x/player_image1.shape[2]*2.0) - 1
        pt_y_scaled = (pt_y/player_image1.shape[3]*2) - 1
        #print(pt_x_scaled, pt_y_scaled)
    
        if  pt_y_scaled <= 0.5:
            acceleration_1 = 1
            steer_1 = pt_x_scaled * 1.25
        else:
            acceleration_1 = 0
            brake_1 = True
            steer_1 = -((pt_x_scaled) * 1.25 + 0.1)

        pt2= model.detect(player_image2)
        pt_score2 = pt[0][0]
        pt2_x = float(pt[0][1])
        pt2_y = float(pt[0][2])
        #print(pt2_x, pt2_y)
        drift_2= False
        brake_2=False
        acceleration_2 = 0.1
        steer_2 = 0
        #print(player_image2.shape[3], player_image2.shape[2])
        pt2_x_scaled = (pt2_x/player_image2.shape[2]*2.0) - 1
        pt2_y_scaled = (pt2_y/player_image2.shape[3]*2) - 1
            #print(pt2_x_scaled, pt2_y_scaled)
            # TODO: Change me. I'm just cruising straight

        if  pt2_y_scaled <= 0.5:
            acceleration_2 = 1
            steer_2 = pt2_x_scaled * 1.25
        else:
            acceleration_2 = 0
            brake_2 = True
            steer_2 = -((pt2_x_scaled) * 1.25 + 0.1)
        
        # Control steering
        #steering_sensitivity = 2.5  # Increase this to make steering more sensitive
        #steer_1 = np.clip(pt_x_scaled * steering_sensitivity, -1, 1)

        return [dict(acceleration=acceleration_1, steer= steer_1, drift=drift_1, brake=brake_1), dict(acceleration=acceleration_2, steer= steer_2, drift=drift_2, brake=brake_2)]
        #return [dict(acceleration=1, steer=0)] * self.num_players
