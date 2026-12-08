"""Public checks: signatures, small worked examples from the handout, and answer formats.
Passing these does not guarantee full credit. The autograder uses more cases."""
import inspect,math
import numpy as np
SIGNATURES={'bellman_q':['P','V','gamma'],'value_iteration':['P','gamma','theta','max_sweeps'],'greedy_policy':['Q'],
 'epsilon_greedy':['q_values','epsilon','rng'],'q_learning_update':['Q','s','a','r','s_next','terminated','alpha','gamma'],
 'n_step_return':['rewards','tau','n','T','gamma','q_bootstrap'],'n_step_sarsa_update':['Q','states','actions','rewards','tau','n','T','alpha','gamma']}
GROUPS={'p1':['bellman_q','value_iteration','greedy_policy'],'p2':['epsilon_greedy','q_learning_update'],'p3':['n_step_return','n_step_sarsa_update']}
NUMBERS=['Q_BELLMAN','Q_QLEARN','Q_SARSA','Q_NSTEP','Q_NSTEP_END'];LETTERS=['Q_CLIFF_ONLINE','Q_OFFPOLICY','Q_N_LARGE','Q_TRUNCATION']
# A two state chain: from state 0, action 0 reaches state 1 (reward 0) and action 1 ends (reward 1).
CHAIN={0:{0:[(1.,1,0.,False)],1:[(1.,0,1.,True)]},1:{0:[(.5,1,-1.,False),(.5,0,2.,True)],1:[(1.,1,0.,False)]}}

def examples(student,name):
    f=getattr(student,name)
    if name=='bellman_q':
        Q=np.asarray(f(CHAIN,np.array([10.,4.]),.5));assert Q.shape==(2,2),'Return an array of shape (S, A).'
        assert np.allclose(Q,[[2.,1.],[1.5,2.]]),f'Expected [[2, 1], [1.5, 2]], got {Q.tolist()}'
    elif name=='value_iteration':
        V,Q=f(CHAIN,.5,1e-12,10000);assert np.allclose(V,[1.,2/3],atol=1e-8),f'Expected V close to [1, 2/3], got {np.asarray(V).tolist()}'
    elif name=='greedy_policy':
        assert list(f(np.array([[1.,3.,3.],[0.,0.,0.],[-1.,-2.,-.5]])))==[1,0,2],'Use the first maximizing action.'
    elif name=='epsilon_greedy':
        rng=np.random.default_rng(0);assert f(np.array([0.,2.,2.]),0.,rng)==1,'With epsilon 0, return the first maximizing action.'
        a,b=np.random.default_rng(5),np.random.default_rng(5);u=b.random();expected=int(b.integers(3)) if u<.9 else 1
        assert f(np.array([0.,2.,1.]),.9,a)==expected,'Draw u = rng.random(), then rng.integers(A) only if u < epsilon.'
    elif name=='q_learning_update':
        Q=np.zeros((2,4));Q[0,1]=-5.;Q[1]=[-4.,-6.,-3.,-7.]
        d=f(Q,0,1,-1.,1,False,.5,1.);assert np.isclose(Q[0,1],-4.5) and np.isclose(d,1.),'Handout example: new value -4.5, TD error 1.'
    elif name=='n_step_return':
        G=f([0.,-1.,-1.,-1.],0,3,math.inf,.9,-10.);assert np.isclose(G,-10.),f'Handout example: expected -10, got {G}'
    elif name=='n_step_sarsa_update':
        Q=np.zeros((3,2));Q[2,1]=4.;G=f(Q,[0,1,2],[0,1,1],[0.,1.,1.],0,2,math.inf,.5,1.)
        assert np.isclose(G,6.) and np.isclose(Q[0,0],3.),'Expected G = 1 + 1 + Q[2, 1] = 6 and Q[0, 0] = 3.'

def run(student,answers,part='all'):
    outcomes=[]
    def test(label,fn):
        try:fn();outcomes.append(True);print('PASS',label)
        except Exception as exc:outcomes.append(False);print('CHECK',label,':',type(exc).__name__,str(exc))
    def signature(name):
        f=getattr(student,name)
        assert list(inspect.signature(f).parameters)==SIGNATURES[name],'Keep the supplied function signature.'
        assert 'NotImplementedError' not in f.__code__.co_names,'Complete this function.'
    for group,names in GROUPS.items():
        if part not in ('all',group):continue
        for name in names:
            test(name+' signature',lambda n=name:signature(n))
            if outcomes[-1]:test(name+' example',lambda n=name:examples(student,n))
    def number(name):
        v=getattr(answers,name);assert type(v) in (int,float) and math.isfinite(v),'Enter a finite Python number.'
    def letter(name):
        v=getattr(answers,name);assert isinstance(v,str) and v.strip().upper() in ('A','B','C','D'),'Enter one option letter.'
    if part in ('all','answers'):
        for name in NUMBERS:test(name+' format',lambda n=name:number(n))
        for name in LETTERS:test(name+' format',lambda n=name:letter(n))
    print('Checks finished. Passing them does not guarantee full credit.')
    return bool(outcomes) and all(outcomes)
