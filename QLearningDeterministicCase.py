from environment import STATES, ACTIONS, TERMINAL_STATES, reward, next_state

def q_learning(gamma, epsilon=1e-6):
    Q = {(s, a): 0 for s in STATES for a in ACTIONS}

    while True:
        delta = 0
        for s in STATES:
            if s in TERMINAL_STATES:
                continue
            for a in ACTIONS:
                s1 = next_state(s, a)
                q = reward(s1) + gamma * max(Q[(s1, a1)] for a1 in ACTIONS)
                delta = max(delta, abs(Q[(s, a)] - q))
                Q[(s, a)] = q
        if delta < epsilon:
            break

    policy = {}
    for s in STATES:
        if s in TERMINAL_STATES:
            continue
        policy[s] = max(ACTIONS, key=lambda a: Q[(s, a)])

    return Q, policy

if __name__ == "__main__":
    for gamma in [0.9, 0.5, 0.1]:
        Q, policy = q_learning(gamma)
        print(f"\nQ-Learning (γ={gamma})")
        print("Policy:", policy)
