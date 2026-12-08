"""Supplied training and evaluation loops. They call the functions you write."""
from time import perf_counter
from .runtime import np,math,configure
from .envs import make,info,model


def _epsilon(schedule,episode):
    if isinstance(schedule,(int,float)):return float(schedule)
    start,end,episodes=schedule
    return float(end+(start-end)*max(0.,1.-episode/episodes))


def run_value_iteration(student,name,gamma=None,theta=1e-10):
    """Solve a known model with your value_iteration and greedy_policy."""
    gamma=info(name)['gamma'] if gamma is None else gamma
    V,Q=student.value_iteration(model(name),gamma,theta)
    return dict(algorithm='value iteration',environment=name,V=np.asarray(V),Q=np.asarray(Q),policy=np.asarray(student.greedy_policy(np.asarray(Q))),gamma=gamma)


def run_q_learning(student,name,episodes=500,alpha=0.5,epsilon=0.1,gamma=None,seed=440):
    """Tabular Q-learning with an epsilon-greedy behavior policy."""
    gamma=info(name)['gamma'] if gamma is None else gamma
    configure(seed);rng=np.random.default_rng(seed);started=perf_counter()
    env=make(name);Q=np.zeros((env.observation_space.n,env.action_space.n))
    returns=[];lengths=[]
    try:
        for episode in range(episodes):
            s,_=env.reset(seed=seed if episode==0 else None);eps=_epsilon(epsilon,episode);total=0.;steps=0
            while True:
                a=student.epsilon_greedy(Q[s],eps,rng)
                s_next,r,terminated,truncated,_=env.step(a)
                student.q_learning_update(Q,s,a,float(r),int(s_next),bool(terminated),alpha,gamma)
                total+=r;steps+=1;s=int(s_next)
                if terminated or truncated:break
            returns.append(float(total));lengths.append(steps)
    finally:env.close()
    return dict(algorithm='Q-learning',environment=name,Q=Q,returns=returns,lengths=lengths,seconds=perf_counter()-started,
                config=dict(episodes=episodes,alpha=alpha,epsilon=epsilon,gamma=gamma,seed=seed))


def run_n_step_sarsa(student,name,n=1,episodes=500,alpha=0.5,epsilon=0.1,gamma=None,seed=440):
    """n-step SARSA, following the pseudocode of Sutton and Barto, Section 7.2.
    If the time limit truncates an episode at time t, the remaining updates use shorter
    returns that bootstrap from Q(S_t, A_t), so no information is treated as terminal."""
    gamma=info(name)['gamma'] if gamma is None else gamma
    configure(seed);rng=np.random.default_rng(seed);started=perf_counter()
    env=make(name);Q=np.zeros((env.observation_space.n,env.action_space.n))
    returns=[];lengths=[]
    try:
        for episode in range(episodes):
            eps=_epsilon(epsilon,episode)
            s0,_=env.reset(seed=seed if episode==0 else None)
            states=[int(s0)];actions=[student.epsilon_greedy(Q[s0],eps,rng)];rewards=[0.]
            T=math.inf;t=0;total=0.
            while True:
                if t<T:
                    s_next,r,terminated,truncated,_=env.step(actions[t])
                    rewards.append(float(r));states.append(int(s_next));total+=r
                    if terminated:T=t+1
                    else:actions.append(student.epsilon_greedy(Q[s_next],eps,rng))
                    if truncated and not terminated:
                        for tau in range(max(0,t-n+1),t+1):
                            student.n_step_sarsa_update(Q,states,actions,rewards,tau,t+1-tau,math.inf,alpha,gamma)
                        break
                tau=t-n+1
                if tau>=0:student.n_step_sarsa_update(Q,states,actions,rewards,tau,n,T,alpha,gamma)
                if tau==T-1:break
                t+=1
            returns.append(float(total));lengths.append(len(rewards)-1)
    finally:env.close()
    return dict(algorithm=f'{n}-step SARSA',environment=name,Q=Q,returns=returns,lengths=lengths,seconds=perf_counter()-started,
                config=dict(n=n,episodes=episodes,alpha=alpha,epsilon=epsilon,gamma=gamma,seed=seed))


def greedy_episode(name,Q,seed=1440,max_steps=200,render=False):
    """Run one greedy episode (first maximizing action). Returns states, rewards and frames."""
    env=make(name,render=render);frames=[]
    try:
        s,_=env.reset(seed=seed);states=[int(s)];rewards=[]
        if render:frames.append(env.render())
        for _ in range(max_steps):
            s,r,terminated,truncated,_=env.step(int(np.argmax(Q[s])))
            states.append(int(s));rewards.append(float(r))
            if render:frames.append(env.render())
            if terminated or truncated:break
    finally:env.close()
    return dict(states=states,rewards=rewards,total=float(sum(rewards)),frames=frames)


def evaluate_greedy(name,Q,episodes=100,seed=1440,max_steps=200):
    """Average return of the greedy policy over seeded evaluation episodes."""
    totals=[greedy_episode(name,Q,seed+i,max_steps)['total'] for i in range(episodes)]
    return dict(mean=float(np.mean(totals)),returns=totals,success_rate=float(np.mean([x>0 for x in totals])) if name.startswith('FrozenLake') else None)
