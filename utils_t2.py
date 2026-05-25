import numpy as np
import torch
from enum import IntEnum
from numpy.linalg import inv
from numpy.linalg import norm

global n
n = 1

class Team(IntEnum):
    RED = 0
    BLUE = 1


def video_grid(team1_images, team2_images, team1_state='', team2_state=''):
    from PIL import Image, ImageDraw
    grid = np.hstack((np.vstack(team1_images), np.vstack(team2_images)))
    grid = Image.fromarray(grid)
    grid = grid.resize((grid.width // 2, grid.height // 2))

    draw = ImageDraw.Draw(grid)
    draw.text((20, 20), team1_state, fill=(255, 0, 0))
    draw.text((20, grid.height // 2 + 20), team2_state, fill=(0, 0, 255))
    return grid


def map_image(team1_state, team2_state, soccer_state, resolution=512, extent=65, anti_alias=1):
    BG_COLOR = (0xee, 0xee, 0xec)
    RED_COLOR = (0xa4, 0x00, 0x00)
    BLUE_COLOR = (0x20, 0x4a, 0x87)
    BALL_COLOR = (0x2e, 0x34, 0x36)
    from PIL import Image, ImageDraw
    r = Image.new('RGB', (resolution*anti_alias, resolution*anti_alias), BG_COLOR)

    def _to_coord(x):
        return resolution * anti_alias * (x + extent) / (2 * extent)

    draw = ImageDraw.Draw(r)
    # Let's draw the goal line
    draw.line([(_to_coord(x), _to_coord(y)) for x, _, y in soccer_state['goal_line'][0]], width=5*anti_alias, fill=RED_COLOR)
    draw.line([(_to_coord(x), _to_coord(y)) for x, _, y in soccer_state['goal_line'][1]], width=5*anti_alias, fill=BLUE_COLOR)

    # and the ball
    x, _, y = soccer_state['ball']['location']
    s = soccer_state['ball']['size']
    draw.ellipse((_to_coord(x-s), _to_coord(y-s), _to_coord(x+s), _to_coord(y+s)), width=2*anti_alias, fill=BALL_COLOR)

    # and karts
    for c, s in [(BLUE_COLOR, team1_state), (RED_COLOR, team2_state)]:
        for k in s:
            x, _, y = k['kart']['location']
            fx, _, fy = k['kart']['front']
            sx, _, sy = k['kart']['size']
            s = (sx+sy) / 2
            draw.ellipse((_to_coord(x - s), _to_coord(y - s), _to_coord(x + s), _to_coord(y + s)), width=5*anti_alias, fill=c)
            draw.line((_to_coord(x), _to_coord(y), _to_coord(x+(fx-x)*2), _to_coord(y+(fy-y)*2)), width=4*anti_alias, fill=0)

    if anti_alias == 1:
        return r
    return r.resize((resolution, resolution), resample=Image.ANTIALIAS)


# Recording functionality
class BaseRecorder:
    def __call__(self, team1_state, team2_state, soccer_state, actions, team1_images=None, team2_images=None):
        
        raise NotImplementedError

    def __and__(self, other):
        return MultiRecorder(self, other)

    def __rand__(self, other):
        return MultiRecorder(self, other)

#### sain code start

def get_ball_screen_loc(team_state,soccer_state):
    #print ('kart world location      : ' , team_state['kart']['location'])
    proj = np.array(team_state['camera']['projection']).T  ### sain code
    view = np.array(team_state['camera']['view']).T  ### sain code
    #print(view)
    #print(team_state['kart']['location'])
    #print(team_state['kart']['rotation'])
    ball_world_loc = np.array(soccer_state['ball']['location'])
    kart_world_loc = np.array(team_state['kart']['location'])
    p = proj @ view @ np.array(list(ball_world_loc) + [1])
    n_ball_screen_loc = np.clip(np.array([p[0] / p[-1], -p[1] / p[-1]]), -1, 1)
    #c_kart =  view @ np.array(list(kart_world_loc) + [1])
    #print(c_kart)
    #c_ball = view @ np.array(list(ball_world_loc) + [1])
    #print(c_kart)
    #p_kart = proj @ view @ np.array(list(kart_world_loc) + [1])
    #print ('kart screen location     : ' , p_kart)
    #kart_screen_loc = np.clip(np.array([p_kart[0] / p_kart[-1], -p_kart[1] / p_kart[-1]]), -1, 1)
    #print ('kart normalized location : ', kart_screen_loc)
    #print ('ball world location      : ' , ball_world_loc)
    #ball_rel_loc = np.array([c_ball[0]-c_kart[0],c_ball[1]-c_kart[1],c_ball[2]-c_kart[2], c_ball[3]])
    #print(ball_rel_loc)

    #print(c_ball)
    #p = proj @ np.array(list(ball_rel_loc))
    #print(p)
    #print ('ball screen location     : ', p)
    #ball_rel_loc2 = np.clip(np.array([p[0] / p[-1], p[1] / p[-1]]), -1, 1)
    #print ('ball normalized location : ', ball_screen_loc2)
    #view2 = np.array(team_state['camera']['view'])
    #print ('camera location          : ', torch.inverse(torch.tensor(view))[-1])

    #proj = np.array(team_state['camera']['projection']).T  ### sain code
    #view = np.array(team_state['camera']['view']).T  ### sain code
    #ball_world_loc = np.array(soccer_state['ball']['location'])
    #p = proj @ view @ np.array(list(ball_world_loc) + [1])
    #ball_screen_loc = np.clip(np.array([p[0] / p[-1], p[1] / p[-1]]), -1, 1)
    #ball_cam_loc = inv(proj) @ ball_screen_loc
    #n_ball_cam_loc = np.clip(np.array([ball_cam_loc[0] / ball_cam_loc[-1], -ball_cam_loc[1] / ball_cam_loc[-1], ball_cam_loc[2] / ball_cam_loc[-1]]), 1)
    #mag_n_ball_cam_loc = norm(n_ball_cam_loc)
    #unit_n_ball_cam_loc = np.array([n_ball_cam_loc[0] / mag_n_ball_cam_loc, n_ball_cam_loc[1] / mag_n_ball_cam_loc, n_ball_cam_loc[2] / mag_n_ball_cam_loc])



    return (n_ball_screen_loc)

### sain code end

class MultiRecorder(BaseRecorder):
    def __init__(self, *recorders):
        self._r = [r for r in recorders if r]

    def __call__(self, *args, **kwargs):
        for r in self._r:
            r(*args, **kwargs)


class VideoRecorder(BaseRecorder):
    """
        Produces pretty output videos
    """
    def __init__(self, video_file):
        import imageio
        self._writer = imageio.get_writer(video_file, fps=20)

    def __call__(self, team1_state, team2_state, soccer_state, actions, team1_images=None, team2_images=None):
        if team1_images and team2_images:
            self._writer.append_data(np.array(video_grid(team1_images, team2_images,
                                                         'Blue: %d' % soccer_state['score'][1],
                                                         'Red: %d' % soccer_state['score'][0])))
        else:
            self._writer.append_data(np.array(map_image(team1_state, team2_state, soccer_state)))

    def __del__(self):
        if hasattr(self, '_writer'):
            self._writer.close()


class DataRecorder(BaseRecorder):
    def __init__(self, record_images=True):
        self._record_images = record_images
        self._data = []

    def __call__(self, team1_state, team2_state, soccer_state, actions, team1_images=None, team2_images=None):
        data = dict(team1_state=team1_state, team2_state=team2_state, soccer_state=soccer_state, actions=actions)
        if self._record_images:
            data['team1_images'] = team1_images
            data['team2_images'] = team2_images
        self._data.append(data)

    def data(self):
        return self._data

    def reset(self):
        self._data = []


class StateRecorder(BaseRecorder):
    def __init__(self, state_action_file, record_images=True):
        self._record_images = record_images
        self._f = open(state_action_file, 'wb')

    def __call__(self, team1_state, team2_state, soccer_state, actions, team1_images=None, team2_images=None):
        from pickle import dump
        global n
        #print('index: ', n)
        #data = dict(team1_state=team1_state, team2_state=team2_state, soccer_state=soccer_state, actions=actions) ### sain code
        data_1_0 = get_ball_screen_loc (team1_state[0],soccer_state)        ### sain code
        data_1_1 = get_ball_screen_loc (team1_state[1],soccer_state)        ### sain code
        data_2_0 = get_ball_screen_loc (team2_state[0],soccer_state)        ### sain code
        data_2_1 = get_ball_screen_loc (team2_state[1],soccer_state)        ### sain code
        #data = dict( soccer_state=soccer_state['ball']['location']) ### sain code
        if self._record_images:
            team1_images = team1_images
            team2_images = team2_images
        px1, py1 = data_1_0
        px2, py2 = data_1_1
        ptx1, pty1 = data_2_0
        ptx2, pty2 = data_2_1

        team1_image_tensor = torch.Tensor(team1_images)
        team2_image_tensor = torch.Tensor(team2_images)
        image_1_0, image_1_1 = torch.vsplit(team1_image_tensor,2)
        image_1_0 = image_1_0.squeeze(0).cpu().detach().numpy()
        image_1_1 = image_1_1.squeeze(0).cpu().detach().numpy()
        image_2_0, image_2_1 = torch.vsplit(team2_image_tensor,2)
        image_2_0 = image_2_0.squeeze(0).cpu().detach().numpy()
        image_2_1 = image_2_1.squeeze(0).cpu().detach().numpy()

        #dump(data_1_0, self._f)
        #dump(data_1_1, self._f)
        #dump(data_2_0, self._f)
        #dump(data_2_1, self._f)
        #dump(image_1_0, self._f)
        #dump(image_1_1, self._f)
        #dump(image_2_0, self._f)
        #dump(image_2_1, self._f)
        #self._f.flush()
        from PIL import Image
        from os import path
        #global n
        if abs(px1) != 1 or abs(py1) != 1:
            fn = path.join('data/junk2/', str(n))
            Image.fromarray((image_1_0 * 1).astype(np.uint8)).convert('RGB').save(fn + '_im.jpg')
            with open(fn + '_pt.csv', 'w') as f:
                f.write('%0.1f,%0.1f' % tuple(data_1_0))
            n += 1

        if abs(px2) != 1 or abs(py2) != 1:
            fn = path.join('data/junk2/', str(n))
            Image.fromarray((image_1_1 * 1).astype(np.uint8)).convert('RGB').save(fn + '_im.jpg')
            with open(fn + '_pt.csv', 'w') as f:
                f.write('%0.1f,%0.1f' % tuple(data_1_1))
            n += 1

        if abs(ptx1)!=1 or abs(pty1)!=1:
            fn = path.join('data/junk2/', str(n))
            Image.fromarray((image_2_0 * 1).astype(np.uint8)).convert('RGB').save(fn + '_im.jpg')
            with open(fn + '_pt.csv', 'w') as f:
                f.write('%0.1f,%0.1f' % tuple(data_2_0))
            n += 1

        if abs(ptx2) != 1 or abs(pty2) != 1:
            fn = path.join('data/junk2/', str(n))
            Image.fromarray((image_2_1 * 1).astype(np.uint8)).convert('RGB').save(fn + '_im.jpg')
            with open(fn + '_pt.csv', 'w') as f:
                f.write('%0.1f,%0.1f' % tuple(data_2_1))
            n += 1

            
    def __del__(self):
        if hasattr(self, '_f'):
            self._f.close()


def load_recording(recording):
    from pickle import load
    with open(recording, 'rb') as f:
        while True:
            try:
                yield load(f)
            except EOFError:
                break

