import itertools
import numpy as np
np.set_printoptions(precision=4, suppress=True)
pi = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
STATES = ['Rainy', 'Sunny']
OBS = ['walk', 'shop', 'clean']

def check_model(pi, A, B):
    assert np.allclose(pi.sum(), 1)
    assert np.allclose(A.sum(axis=1), 1), 'A-ийн мөр нийлбэр 1 биш'
    assert np.allclose(B.sum(axis=1), 1), 'B-ийн мөр нийлбэр 1 биш'
check_model(pi, A, B)

def forward(obs, pi, A, B):
    T, N = (len(obs), len(pi))
    alpha = np.zeros((T, N))
    alpha[0] = pi * B[:, obs[0]]
    for t in range(1, T):
        alpha[t] = alpha[t - 1] @ A * B[:, obs[t]]
    return alpha

def brute_force(obs, pi, A, B):
    total = 0.0
    for z in itertools.product(range(len(pi)), repeat=len(obs)):
        p = pi[z[0]] * B[z[0], obs[0]]
        for t in range(1, len(obs)):
            p *= A[z[t - 1], z[t]] * B[z[t], obs[t]]
        total += p
    return total

def filtering(alpha):
    return alpha / alpha.sum(axis=1, keepdims=True)

def predict_next(filt_last, A):
    return filt_last @ A

def viterbi(obs, pi, A, B):
    T, N = (len(obs), len(pi))
    d = np.zeros((T, N))
    bp = np.zeros((T, N), dtype=int)
    d[0] = pi * B[:, obs[0]]
    for t in range(1, T):
        for j in range(N):
            scores = d[t - 1] * A[:, j]
            bp[t, j] = np.argmax(scores)
            d[t, j] = scores[bp[t, j]] * B[j, obs[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(d[-1])
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return (path, d[-1].max(), d, bp)

def forward_scaled(obs, pi, A, B):
    T, N = (len(obs), len(pi))
    alpha_hat = np.zeros((T, N))
    c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum()
    alpha_hat[0] = a / c[0]
    for t in range(1, T):
        a = alpha_hat[t - 1] @ A * B[:, obs[t]]
        c[t] = a.sum()
        alpha_hat[t] = a / c[t]
    return (alpha_hat, np.log(c).sum())

def backward_scaled(obs, A, B):
    T, N = (len(obs), A.shape[0])
    beta = np.zeros((T, N))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1])
        beta[t] /= beta[t].sum()
    return beta

def smoothing(obs, pi, A, B):
    alpha_hat, _ = forward_scaled(obs, pi, A, B)
    beta = backward_scaled(obs, A, B)
    gamma = alpha_hat * beta
    return gamma / gamma.sum(axis=1, keepdims=True)

def viterbi_log(obs, pi, A, B):
    with np.errstate(divide='ignore'):
        lpi, lA, lB = (np.log(pi), np.log(A), np.log(B))
    T, N = (len(obs), len(pi))
    d = np.zeros((T, N))
    bp = np.zeros((T, N), dtype=int)
    d[0] = lpi + lB[:, obs[0]]
    for t in range(1, T):
        for j in range(N):
            scores = d[t - 1] + lA[:, j]
            bp[t, j] = np.argmax(scores)
            d[t, j] = scores[bp[t, j]] + lB[j, obs[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(d[-1])
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return (path, d[-1].max())

def simulate(T, pi, A, B, seed):
    rng = np.random.default_rng(seed)
    N, K = B.shape
    z = np.zeros(T, dtype=int)
    o = np.zeros(T, dtype=int)
    z[0] = rng.choice(N, p=pi)
    o[0] = rng.choice(K, p=B[z[0]])
    for t in range(1, T):
        z[t] = rng.choice(N, p=A[z[t - 1]])
        o[t] = rng.choice(K, p=B[z[t]])
    return (z, o)

def unscaled_underflow_demo(obs_sim):
    alpha = forward(obs_sim, pi, A, B)
    return alpha.sum(axis=1)

def run_accuracy_experiment(seeds=(0, 1, 2, 3, 4), T=1000):
    rows = []
    for seed in seeds:
        z, o = simulate(T, pi, A, B, seed)
        filt, logp = forward_scaled(o, pi, A, B)
        smooth = smoothing(o, pi, A, B)
        vpath, _ = viterbi_log(o, pi, A, B)
        acc_f = np.mean(np.argmax(filt, axis=1) == z)
        acc_s = np.mean(np.argmax(smooth, axis=1) == z)
        acc_v = np.mean(vpath == z)
        acc_b = np.mean(z == 0)
        rows.append((seed, logp, acc_f, acc_s, acc_v, acc_b))
    return rows
OWN_STATES = ['Active', 'Tired']
OWN_OBS = ['gym', 'rest', 'short_sleep']
OWN_pi = np.array([0.5, 0.5])
OWN_A = np.array([[0.7, 0.3], [0.4, 0.6]])
OWN_B = np.array([[0.5, 0.3, 0.2], [0.1, 0.3, 0.6]])
OWN_SEQ = [0, 1, 2, 2, 0]

def own_model_report():
    check_model(OWN_pi, OWN_A, OWN_B)
    alpha = forward(OWN_SEQ, OWN_pi, OWN_A, OWN_B)
    p_seq = alpha[-1].sum()
    p_brute = brute_force(OWN_SEQ, OWN_pi, OWN_A, OWN_B)
    filt = filtering(alpha)
    path, pv, _, _ = viterbi(OWN_SEQ, OWN_pi, OWN_A, OWN_B)
    return (p_seq, p_brute, filt, path, pv)
if __name__ == '__main__':
    print('=== Алхам 1 ===')
    print('Мөр нийлбэр A:', A.sum(axis=1), ' B:', B.sum(axis=1))
    print('P(o1=walk) =', (pi * B[:, 0]).sum())
    obs = [0, 1, 2]
    print('\n=== Алхам 2-3: forward ===')
    alpha = forward(obs, pi, A, B)
    print('alpha:\n', alpha)
    print('P(obs) forward   =', alpha[-1].sum())
    print('P(obs) brute     =', brute_force(obs, pi, A, B))
    print('\n=== Алхам 4: фильтр ===')
    filt = filtering(alpha)
    print('filtering:\n', filt)
    print('prediction t+1 =', predict_next(filt[-1], A))
    print('\n=== Алхам 5: Viterbi ===')
    path, pv, d, bp = viterbi(obs, pi, A, B)
    print('d:\n', d)
    print('backpointer:\n', bp)
    print('path:', [STATES[s] for s in path], ' P =', pv)
    print('Нийт магадлалд эзлэх хувь:', pv / alpha[-1].sum())
    print('\n=== Алхам 6: фильтр vs Viterbi ===')
    obs6 = [2, 2, 0, 0, 1]
    f6 = filtering(forward(obs6, pi, A, B))
    p6, pv6, _, _ = viterbi(obs6, pi, A, B)
    for t in range(len(obs6)):
        print(t + 1, OBS[obs6[t]], round(f6[t, 0], 4), STATES[np.argmax(f6[t])], STATES[p6[t]])
    print('Viterbi P =', pv6)
    print('\n=== Алхам 7: underflow ===')
    z, o = simulate(1000, pi, A, B, seed=0)
    sums = unscaled_underflow_demo(o)
    for t in [100, 300, 500, 700, 900]:
        s = sums[t - 1]
        print(f't={t}: sum={s:.3e}  log10={(np.log10(s) if s > 0 else float('-inf')):.1f}')
    zero_at = np.argmax(sums == 0) + 1 if (sums == 0).any() else None
    print('Анх 0 болсон алхам:', zero_at)
    print('\n=== Алхам 8: масштаблалт ба нарийвчлал ===')
    print(f'{'seed':>4} {'logP':>10} {'filter':>8} {'smooth':>8} {'vit':>8} {'base':>8}')
    for seed, logp, af, as_, av, ab in run_accuracy_experiment():
        print(f'{seed:>4} {logp:>10.2f} {af:>8.4f} {as_:>8.4f} {av:>8.4f} {ab:>8.4f}')
    print('\n=== 12.9: өөрийн HMM ===')
    p_seq, p_brute, filt_own, path_own, pv_own = own_model_report()
    print('P(obs) forward =', p_seq, ' brute =', p_brute)
    for t, ob in enumerate(OWN_SEQ):
        print(t + 1, OWN_OBS[ob], np.round(filt_own[t], 4), OWN_STATES[np.argmax(filt_own[t])], OWN_STATES[path_own[t]])
    print('Viterbi зам:', [OWN_STATES[s] for s in path_own], 'P =', pv_own)