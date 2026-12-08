"""Plots and videos drawn on frames rendered by the simulator."""
from pathlib import Path
from .runtime import np
from .envs import info,screenshot,special_cells,terminal_states
from .trainers import greedy_episode


def _axes(ax,size):
    import matplotlib.pyplot as plt
    if ax is None:_,ax=plt.subplots(figsize=size)
    return ax


def show_environment(name,ax=None,title=None):
    """Show a rendered screenshot of the environment at its start state."""
    frame=screenshot(name);ax=_axes(ax,(9,3.2) if name.startswith('Cliff') else (3.6,3.6))
    ax.imshow(frame);ax.set_axis_off();ax.set_title(title or name)
    return ax


def greedy_path(name,Q,max_steps=100):
    """States visited by the greedy policy from the start (deterministic environments)."""
    return greedy_episode(name,Q,max_steps=max_steps)['states']


def plot_policy(name,Q,ax=None,title=None,values=True,path=None,value_range=None):
    """Draw greedy arrows, max_a Q shading and (optionally) the greedy path on a rendered frame."""
    import matplotlib.pyplot as plt
    rows,cols=info(name)['shape'];frame=screenshot(name)
    h,w=frame.shape[0]/rows,frame.shape[1]/cols
    ax=_axes(ax,(10,3.6) if name.startswith('Cliff') else (4,4));ax.imshow(frame)
    cells=special_cells(name);skip=set(cells['goal']+cells['unsafe'])
    V=np.asarray(Q).max(1).reshape(rows,cols)
    if values:
        mask=np.ones((rows,cols),bool)
        for r,c in skip:mask[r,c]=False
        lo,hi=value_range or (V[mask].min(),V[mask].max())
        shade=np.ma.masked_where(~mask,V)
        im=ax.imshow(shade,cmap='viridis',alpha=.45,vmin=lo,vmax=hi,extent=(0,frame.shape[1],frame.shape[0],0),interpolation='nearest')
        plt.colorbar(im,ax=ax,fraction=.025 if name.startswith('Cliff') else .046,pad=.01,label=r'$\max_a Q(s,a)$')
    arrows=info(name)['arrows']
    for s in range(rows*cols):
        r,c=divmod(s,cols)
        if (r,c) in skip:continue
        dx,dy=arrows[int(np.argmax(Q[s]))];x,y=(c+.5)*w,(r+.5)*h
        ax.annotate('',xy=(x+.3*w*dx,y+.3*h*dy),xytext=(x-.3*w*dx,y-.3*h*dy),arrowprops=dict(arrowstyle='-|>',color='white',lw=2.2,mutation_scale=14))
        ax.annotate('',xy=(x+.3*w*dx,y+.3*h*dy),xytext=(x-.3*w*dx,y-.3*h*dy),arrowprops=dict(arrowstyle='-|>',color='black',lw=1.0,mutation_scale=11))
    if path is None:path=name.startswith('Cliff')
    if path:
        states=greedy_path(name,Q);xs=[(s%cols+.5)*w for s in states];ys=[(s//cols+.5)*h for s in states]
        ax.plot(xs,ys,color='#ff3b30',lw=3,alpha=.85)
    ax.set_axis_off();ax.set_title(title or name)
    return ax


def compare_policies(name,results,titles=None,values=False):
    """Draw several learned policies one above the other on the same environment."""
    import matplotlib.pyplot as plt
    tall=name.startswith('Cliff')
    fig,axes=plt.subplots(len(results),1,figsize=(10,3.3*len(results))) if tall else plt.subplots(1,len(results),figsize=(4.2*len(results),4.2))
    axes=np.atleast_1d(axes)
    for i,(ax,res) in enumerate(zip(axes,results)):
        label=(titles[i] if titles else res['algorithm'])
        plot_policy(name,res['Q'],ax=ax,title=label,values=values)
    fig.tight_layout();return fig


def plot_learning_curves(results,window=20,ylim=None,ax=None,title='Sum of rewards during episode'):
    """Moving average of the return of each training episode (Sutton and Barto, Figure 6.4 style)."""
    ax=_axes(ax,(7,3.6))
    for res in results:
        y=np.asarray(res['returns'],float);k=min(window,len(y))
        smooth=np.convolve(y,np.ones(k)/k,mode='valid')
        ax.plot(np.arange(k,len(y)+1),smooth,label=res['algorithm'],lw=2)
    ax.set(xlabel='Episode',ylabel=f'Return ({window} episode average)',title=title)
    if ylim:ax.set_ylim(*ylim)
    ax.grid(alpha=.3);ax.legend();return ax


ARROW={'up':'\u2191','down':'\u2193','left':'\u2190','right':'\u2192'}

def _font(size):
    from PIL import ImageFont
    import matplotlib
    from pathlib import Path as _P
    return ImageFont.truetype(str(_P(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),size)


def _step_note(name,P,s,a,s_next,r,state):
    """Short caption for one step, computed from the known model."""
    rows,cols=info(name)['shape'];arrows=info(name)['arrows'];names=info(name)['names']
    word=names[a];text=f'chose {ARROW[word]}';note='';key=False
    dx,dy=arrows[a];r0,c0=divmod(s,cols);intended=min(max(r0+dy,0),rows-1)*cols+min(max(c0+dx,0),cols-1)
    if name.startswith('FrozenLake'):
        holes=set(terminal_states(name))-{rows*cols-1}
        risk=sum(p for p,n,_,_ in P[s][a] if n in holes)
        if intended==s:text+=' into the wall'
        if s_next!=intended:
            r1,c1=divmod(s_next,cols);move={(-1,0):'up',(1,0):'down',(0,-1):'left',(0,1):'right'}.get((r1-r0,c1-c0))
            text+=f'  \u00b7  slipped {ARROW[move]}' if move else '  \u00b7  slipped, stayed put'
        state['risk']=risk
        unavoidable=s_next not in holes and s_next!=rows*cols-1 and min(sum(p for p,n,_,_ in P[s_next][b] if n in holes) for b in P[s_next])>0
        if unavoidable:note,key='on the one risky cell: every move here can slip into a hole (33%)',True
        elif intended==s and state['wall_notes']<2:note,key='a slip can only go sideways, never into a hole',True;state['wall_notes']+=1
    elif r<=-100:note,key='fell off the cliff: \u2212100 and back to start',True
    return text,note,key


def _annotate(frame,scale,header,right,line,note):
    from PIL import Image,ImageDraw
    img=Image.fromarray(frame)
    if scale!=1:img=img.resize((int(img.width*scale),int(img.height*scale)),Image.NEAREST)
    W=-(-img.width//16)*16;bar=66;H=-(-(img.height+bar)//16)*16
    out=Image.new('RGB',(W,H),(24,24,28));out.paste(img,(0,0));d=ImageDraw.Draw(out);y=img.height
    big,small=_font(15),_font(13)
    d.text((10,y+6),header,font=big,fill=(255,255,255))
    d.text((W-10,y+6),right,font=big,fill=(200,200,200),anchor='ra')
    d.text((10,y+27),line,font=small,fill=(225,225,225))
    if note:d.text((10,y+45),note,font=small,fill=(255,196,0))
    return np.asarray(out)


def record_video(name,Q,path,episodes=1,seed=1440,max_steps=100,hold=4,label=None,intro=None,annotate=True):
    """Record greedy episodes to an mp4 file using frames rendered by the simulator.
    With annotate=True each frame gets a short caption: the chosen action, slips, risks and the outcome."""
    import imageio.v2 as imageio
    from .envs import model
    lake=name.startswith('FrozenLake');fps=3 if lake else 4;scale=2 if lake else 1
    P=model(name);label=label or 'greedy policy';state=dict(wall_notes=0,risk=0.)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with imageio.get_writer(str(path),fps=fps,macro_block_size=16,codec='libx264',quality=8,pixelformat='yuv420p') as writer:
        for i in range(episodes):
            ep=greedy_episode(name,Q,seed=seed+i,max_steps=max_steps,render=True);frames,states,rewards=ep['frames'],ep['states'],ep['rewards']
            if not annotate:
                for frame in frames+[frames[-1]]*hold:writer.append_data(_pad(frame))
                continue
            head=f'{label}  \u00b7  episode {i+1}/{episodes}' if episodes>1 else label
            first=intro if (intro and i==0) else 'start'
            for _ in range(hold if i==0 and intro else 2):writer.append_data(_annotate(frames[0],scale,head,'step 0','',first))
            total=0.
            for t,(s,s2,r) in enumerate(zip(states[:-1],states[1:],rewards)):
                total+=r;a=int(np.argmax(Q[s]));line,note,key=_step_note(name,P,s,a,s2,r,state)
                last=t==len(rewards)-1
                if last:
                    if lake:note=f'reached the goal in {t+1} steps' if r>0 else (f"fell into a hole: a {state['risk']:.0%} risk no move could avoid" if t+1<max_steps and state['risk']>0 else 'fell into a hole' if t+1<max_steps else 'time limit reached')
                    else:note=f'goal  \u00b7  return {total:g}'
                    key=True
                right=f'step {t+1}  \u00b7  return {total:g}'
                for _ in range(hold if last else (3 if key else 1)):writer.append_data(_annotate(frames[t+1],scale,head,right,line,note))
    return str(path)


def _pad(frame):
    h,w=frame.shape[:2];H,W=-(-h//16)*16,-(-w//16)*16
    if (H,W)==(h,w):return frame
    out=np.zeros((H,W,3),frame.dtype);out[:h,:w]=frame;return out


def show_video(path,width=720):
    """Embed an mp4 file in the notebook."""
    from IPython.display import Video
    return Video(str(path),embed=True,width=width,html_attributes='controls loop autoplay muted')


def plot_values(name,V,ax=None,title=None):
    """Show a state value table as numbers over the rendered frame."""
    rows,cols=info(name)['shape'];frame=screenshot(name);h,w=frame.shape[0]/rows,frame.shape[1]/cols
    ax=_axes(ax,(10,3.6) if name.startswith('Cliff') else (4,4));ax.imshow(frame)
    for s in range(rows*cols):
        r,c=divmod(s,cols)
        if s in terminal_states(name) or (name.startswith('Cliff') and (r,c) in special_cells(name)['unsafe']):continue
        ax.text((c+.5)*w,(r+.5)*h,f'{V[s]:.2f}' if abs(V[s])<10 else f'{V[s]:.0f}',ha='center',va='center',fontsize=9,color='white',
                bbox=dict(boxstyle='round,pad=.2',fc='black',alpha=.6,lw=0))
    ax.set_axis_off();ax.set_title(title or name);return ax
