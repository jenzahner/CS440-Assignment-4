"""Headless rendering defaults and reproducible seeding."""
import math,os,random,sys,warnings
if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
warnings.filterwarnings('ignore',message='.*pkg_resources.*')
import numpy as np

def configure(seed=440):
    random.seed(seed);np.random.seed(seed)
