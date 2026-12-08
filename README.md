# Assignment 4: Temporal-Difference Control with SARSA and Q-learning

Release: November 25, 2026  
Deadline: December 13, 2026 at 10:00 PM Eastern Time  
Teams: up to four students

Read [HW4.pdf](HW4.pdf), then complete `hw4.ipynb`. You write seven short NumPy functions: the Bellman lookahead, value iteration, the greedy policy, epsilon-greedy action selection, the Q-learning update, the n-step return and the n-step SARSA update. The environments (Gymnasium CliffWalking-v1 and FrozenLake-v1), rendering, training loops, plots and videos are supplied in `code/hw4lib`.

Use Python 3.10 or newer. Run `bash setup.sh` once. It uses your `python3` to create `.venv` with the required packages, then registers the CS440 HW4 kernel for Jupyter or VS Code. On Windows, run `py -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt` and `.venv\Scripts\python -m ipykernel install --user --name cs440-hw4`. No GPU, PyTorch or physics simulator is needed.

`videos/` holds greedy evaluation videos of reference SARSA and Q-learning agents, so you can see what a correct solution does. `figures/` holds the simulator screenshots and reference plots used in the handout. Training on CliffWalking takes about a second and on FrozenLake a few seconds.

Keep the supplied function names and signatures. Save the notebook before running `check()`, which loads your saved code and answers, runs small examples and checks formats. Submit one completed `hw4.ipynb` per team on Gradescope and add all team members. Late submissions receive zero. Follow the course academic integrity policy.

The editable handout is `HW4.tex`.
