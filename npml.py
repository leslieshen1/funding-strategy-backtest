"""Minimal numpy ML (no sklearn in sandbox): ridge regression and histogram gradient-boosted trees (squared or quantile loss)."""
import numpy as np
class Ridge:
    def __init__(self, alpha=10.0): self.a = alpha
    def fit(self, X, y):
        self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0) + 1e-9; Z = self._z(X)
        A = Z.T @ Z + self.a * np.eye(Z.shape[1]); self.w = np.linalg.solve(A, Z.T @ (y - y.mean())); self.b = y.mean(); return self
    def _z(self, X): Z = (X - self.mu) / self.sd; Z[~np.isfinite(Z)] = 0; return Z
    def predict(self, X): return self._z(X) @ self.w + self.b
class GBDT:
    def __init__(self, n=200, lr=0.05, depth=3, min_leaf=200, bins=32, loss='l2', q=0.5, l2=1.0, seed=0):
        self.__dict__.update(n=n, lr=lr, depth=depth, min_leaf=min_leaf, bins=bins, loss=loss, q=q, l2=l2)
    def _bin(self, X):
        B = np.zeros(X.shape, np.int16)
        for j in range(X.shape[1]):
            x = X[:, j]; B[:, j] = np.where(np.isfinite(x), np.searchsorted(self.edges[j], np.nan_to_num(x), side='right'), 0)
        return B
    def fit(self, X, y):
        self.edges = []
        for j in range(X.shape[1]):
            x = X[np.isfinite(X[:, j]), j]; e = np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)[1:-1])) if len(x) else np.array([0.0]); self.edges.append(e)
        B = self._bin(X).astype(np.int64) + 1          # 0 = missing
        self.base = np.quantile(y, self.q) if self.loss == 'quantile' else y.mean(); f = np.full(len(y), self.base); self.trees = []
        for _ in range(self.n):
            g = (y - f) if self.loss == 'l2' else np.where(y > f, self.q, self.q - 1)
            tree = self._grow(B, g, np.arange(len(y)), 0); self.trees.append(tree); f += self.lr * self._pred_tree(tree, B)
        return self
    def _grow(self, B, g, idx, dep):
        val = g[idx].sum() / (len(idx) + self.l2)
        if dep >= self.depth or len(idx) < 2 * self.min_leaf: return ('leaf', val)
        best = None; G = g[idx]; tot = G.sum(); n = len(idx)
        for j in range(B.shape[1]):
            b = B[idx, j]; nb = self.bins + 2
            sg = np.bincount(b, weights=G, minlength=nb); sc = np.bincount(b, minlength=nb)
            cg = np.cumsum(sg)[:-1]; cc = np.cumsum(sc)[:-1]
            ok = (cc >= self.min_leaf) & (n - cc >= self.min_leaf)
            if not ok.any(): continue
            gain = np.where(ok, cg ** 2 / (cc + self.l2) + (tot - cg) ** 2 / (n - cc + self.l2), -np.inf)
            k = int(np.argmax(gain))
            if best is None or gain[k] > best[0]: best = (gain[k], j, k)
        if best is None: return ('leaf', val)
        _, j, k = best; left = idx[B[idx, j] <= k]; right = idx[B[idx, j] > k]
        return ('node', j, k, self._grow(B, g, left, dep + 1), self._grow(B, g, right, dep + 1))
    def _pred_tree(self, t, B):
        out = np.empty(len(B)); stack = [(t, np.arange(len(B)))]
        while stack:
            node, ix = stack.pop()
            if node[0] == 'leaf': out[ix] = node[1]; continue
            _, j, k, l, r = node; m = B[ix, j] <= k; stack.append((l, ix[m])); stack.append((r, ix[~m]))
        return out
    def predict(self, X):
        B = self._bin(X).astype(np.int64) + 1; f = np.full(len(X), self.base)
        for t in self.trees: f += self.lr * self._pred_tree(t, B)
        return f
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return np.corrcoef(ra, rb)[0, 1]

def gbdt_to_json(m, names):
    def ser(t): return {'v': float(t[1])} if t[0] == 'leaf' else {'f': int(t[1]), 'b': int(t[2]), 'l': ser(t[3]), 'r': ser(t[4])}
    return dict(kind='gbdt_l2', features=names, base=float(m.base), lr=float(m.lr), edges=[e.tolist() for e in m.edges], trees=[ser(t) for t in m.trees])

def gbdt_predict_json(J, X):
    """X: rows x features (same order as J['features']); NaN = missing (goes to bin 0)."""
    import numpy as np
    B = np.zeros(X.shape, np.int64)
    for j, e in enumerate(J['edges']):
        x = X[:, j]; B[:, j] = np.where(np.isfinite(x), np.searchsorted(np.asarray(e), np.nan_to_num(x), side='right') + 1, 0)
    out = np.full(len(X), J['base'])
    for t in J['trees']:
        for i in range(len(X)):
            n = t
            while 'v' not in n: n = n['l'] if B[i, n['f']] <= n['b'] else n['r']
            out[i] += J['lr'] * n['v']
    return out
