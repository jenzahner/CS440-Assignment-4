"""Gymnasium environments, their known models and rendered screenshots."""
from .runtime import np
import gymnasium as gym

ENVIRONMENTS={
 'CliffWalking-v1':dict(kwargs=dict(max_episode_steps=2000),gamma=1.0,shape=(4,12),
   arrows={0:(0,-1),1:(1,0),2:(0,1),3:(-1,0)},names=['up','right','down','left']),
 'FrozenLake-v1':dict(kwargs=dict(is_slippery=True),gamma=0.99,shape=(4,4),
   arrows={0:(-1,0),1:(0,1),2:(1,0),3:(0,-1)},names=['left','down','right','up']),
}

def info(name):return ENVIRONMENTS[name]

def make(name,render=False):
    """Create an environment. Students never need to configure the simulator."""
    return gym.make(name,render_mode='rgb_array' if render else None,**info(name)['kwargs'])

def model(name):
    """Return the known model P[s][a] = [(prob, next_state, reward, terminated), ...]."""
    env=make(name)
    try:return {s:{a:[(float(p),int(n),float(r),bool(d)) for p,n,r,d in outs] for a,outs in acts.items()} for s,acts in env.unwrapped.P.items()}
    finally:env.close()

def screenshot(name,state=None):
    """Render one frame from the simulator, optionally with the agent placed at a state."""
    env=make(name,render=True)
    try:
        env.reset(seed=0)
        if state is not None:env.unwrapped.s=int(state)
        return env.render()
    finally:env.close()

def special_cells(name):
    """Return dictionaries of start, goal and unsafe cells as (row, col) tuples."""
    rows,cols=info(name)['shape']
    if name.startswith('CliffWalking'):
        return dict(start=[(3,0)],goal=[(3,11)],unsafe=[(3,c) for c in range(1,11)])
    env=make(name)
    try:desc=env.unwrapped.desc.astype(str)
    finally:env.close()
    find=lambda ch:[(r,c) for r in range(rows) for c in range(cols) if desc[r,c]==ch]
    return dict(start=find('S'),goal=find('G'),unsafe=find('H'))

def terminal_states(name):
    rows,cols=info(name)['shape'];cells=special_cells(name)
    return sorted(r*cols+c for r,c in cells['goal']+(cells['unsafe'] if name.startswith('FrozenLake') else []))
