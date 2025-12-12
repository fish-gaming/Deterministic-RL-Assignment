from environment import STATES, ACTIONS, TERMINAL_STATES, reward, next_state

def value_iteration(gamma, epsilon=1e-6):
    V = {s: 0 for s in STATES}

    while True:
        delta = 0
        for s in STATES:
            if s in TERMINAL_STATES:
                continue
            v = V[s]
            V[s] = max(
                reward(next_state(s, a)) + gamma * V[next_state(s, a)]
                for a in ACTIONS
            )
            delta = max(delta, abs(v - V[s]))
        if delta < epsilon:
            break

    policy = {}
    for s in STATES:
        if s in TERMINAL_STATES:
            continue
        policy[s] = max(
            ACTIONS,
            key=lambda a: reward(next_state(s, a)) + gamma * V[next_state(s, a)]
        )

    return V, policy

if __name__ == "__main__":
    for gamma in [0.9, 0.5, 0.1]:
        V, policy = value_iteration(gamma)
        print(f"\nValue Iteration (γ={gamma})")
        print("Values:", V)
        print("Policy:", policy)
