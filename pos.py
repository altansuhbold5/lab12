import numpy as np
from hmm import viterbi_log
TAGS = ['DET', 'NOUN', 'VERB']
VOCAB = ['the', 'a', 'dog', 'cat', 'walk', 'barks', 'runs']
w2i = {w: i for i, w in enumerate(VOCAB)}
t2i = {t: i for i, t in enumerate(TAGS)}
POS_pi = np.array([0.8, 0.15, 0.05])
POS_A = np.array([[0.05, 0.9, 0.05], [0.1, 0.1, 0.8], [0.5, 0.35, 0.15]])
POS_B = np.array([[0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.3, 0.2, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 0.3, 0.35, 0.35]])

def encode(sentence):
    return [w2i[w] for w in sentence.split()]

def tag_with_prob(sentence, pi, A, B):
    obs = encode(sentence)
    path, logp = viterbi_log(obs, pi, A, B)
    return ([TAGS[s] for s in path], float(np.exp(logp)))
TRAIN = ['the/DET dog/NOUN barks/VERB', 'a/DET cat/NOUN runs/VERB', 'the/DET cat/NOUN walk/VERB', 'a/DET dog/NOUN runs/VERB', 'the/DET walk/NOUN', 'a/DET walk/NOUN barks/VERB']

def parse_train(lines):
    sents = []
    for line in lines:
        pairs = [tok.rsplit('/', 1) for tok in line.split()]
        sents.append([(w, t) for w, t in pairs])
    return sents

def estimate(sents, alpha=1.0):
    N, K = (len(TAGS), len(VOCAB))
    init = np.zeros(N)
    trans = np.zeros((N, N))
    emit = np.zeros((N, K))
    for s in sents:
        init[t2i[s[0][1]]] += 1
        for k, (w, t) in enumerate(s):
            emit[t2i[t], w2i[w]] += 1
            if k > 0:
                trans[t2i[s[k - 1][1]], t2i[t]] += 1
    pi_hat = (init + alpha) / (init + alpha).sum()
    A_hat = (trans + alpha) / (trans + alpha).sum(axis=1, keepdims=True)
    B_hat = (emit + alpha) / (emit + alpha).sum(axis=1, keepdims=True)
    return (pi_hat, A_hat, B_hat, (init, trans, emit))
if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True)
    print('=== Алхам 9: POS тэмдэглэл ===')
    sentences = ['the dog barks', 'the walk', 'a cat walk', 'the barks runs', 'the dog walk']
    for s in sentences:
        tags, p = tag_with_prob(s, POS_pi, POS_A, POS_B)
        print(f'{s:18s} {' '.join(tags):18s} P={p:.6f}')
    print('\n=== 12.8: тоолуураас үнэлэх ===')
    sents = parse_train(TRAIN)
    pi_hat, A_hat, B_hat, (init, trans, emit) = estimate(sents, alpha=1.0)
    print('Тоолсон эхлэл:', init, ' шилжилт:\n', trans, '\n ялгаруулалт:\n', emit)
    print('pi (add-1):', pi_hat)
    print('A  (add-1):\n', A_hat)
    print('B  (add-1):\n', B_hat)
    print('\nТоолуураас үнэлсэн загвараар:')
    for s in ['the barks runs']:
        tags, p = tag_with_prob(s, pi_hat, A_hat, B_hat)
        print(f'{s:18s} {' '.join(tags):18s} P={p:.6e}')
    print('\nТоолуураас үнэлсэн загвараар бусад өгүүлбэр:')
    for s in sentences:
        tags, p = tag_with_prob(s, pi_hat, A_hat, B_hat)
        print(f'{s:18s} {' '.join(tags):18s} P={p:.6e}')