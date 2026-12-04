"""Train the 3D probability field from explicitly identified thin-cake-flour recipes.

The source dataset is retained with flour labels transcribed from source recipes.
Explicit "薄力粉" recipes and generic "小麦粉" in the three registered core-cake
categories enter evaluation and final training; all source recipes remain
available as display points. Anchor estimates are retained as a separate,
explicitly synthetic training set.
"""
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from scipy.spatial import ConvexHull
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KernelDensity

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['fat', 'egg', 'liquid']
ELIGIBLE_FLOUR = '薄力粉'

CAKE_FLOUR_ASSUMED_CATEGORIES = {'パウンドケーキ', 'ジェノワーズ', 'シフォンケーキ'}


def eligible_flour(recipe):
    """Use explicit thin flour, plus the registered assumption for the three core cake classes."""
    flour = str(recipe.get('flour') or '').strip()
    if flour == ELIGIBLE_FLOUR:
        return True
    return flour == '小麦粉' and recipe.get('category') in CAKE_FLOUR_ASSUMED_CATEGORIES


# --- Pluggable estimators -------------------------------------------------
def build_svm(labels=None):
    """Use calibrated CV only when every class has enough observations."""
    counts = np.unique(labels, return_counts=True)[1] if labels is not None else []
    min_count = int(counts.min()) if len(counts) else 0
    if min_count >= 3:
        model = CalibratedClassifierCV(SVC(C=2.0, gamma='scale'), cv=3)
    else:
        # Sparse filtered data cannot support a separate 3-fold calibrator.
        # Keep libsvm's probability fit rather than silently training on
        # ineligible flour types to inflate class counts.
        model = SVC(C=2.0, gamma='scale', probability=True)
    return make_pipeline(StandardScaler(), model)


class KDEClassifier:
    """Class-conditional Gaussian KDE on standardized features + Bayes rule."""
    def __init__(self, bandwidth=None):
        self.bandwidth = bandwidth

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.classes_ = np.array(sorted(set(y)))
        n, d = Z.shape
        h = self.bandwidth if self.bandwidth else n ** (-1.0 / (d + 4))
        self.models_ = {}
        self.log_prior_ = {}
        for c in self.classes_:
            Zc = Z[y == c]
            self.models_[c] = KernelDensity(bandwidth=h).fit(Zc)
            self.log_prior_[c] = np.log(len(Zc) / n)
        return self

    def predict_proba(self, X):
        Z = self.scaler_.transform(X)
        logp = np.column_stack([
            self.models_[c].score_samples(Z) + self.log_prior_[c]
            for c in self.classes_
        ])
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def log_total_density(self, X):
        from scipy.special import logsumexp
        Z = self.scaler_.transform(X)
        cols = np.column_stack([
            self.models_[c].score_samples(Z) + self.log_prior_[c]
            for c in self.classes_
        ])
        return logsumexp(cols, axis=1)


def build_kde():
    return KDEClassifier()


ESTIMATORS = {
    'svm': ('RBF SVM; sparse-data probability fallback when 3-fold calibration is unsupported', build_svm),
    'kde': ('Class-conditional Gaussian KDE (Scott bandwidth) + Bayes; experimental', build_kde),
}


def parse_anchors():
    html = (ROOT / 'index.html').read_text()
    block = re.search(r'const ANCHORS = (\[[\s\S]*?\n\]);', html).group(1)
    anchors = []
    for obj in re.findall(r'\{([^}]*)\}', block):
        def s(key):
            return re.search(rf"{key}:'([^']*)'", obj).group(1)
        def n(key):
            return float(re.search(rf"{key}:([\d.]+)", obj).group(1))
        anchors.append({
            'id': s('id'), 'name': s('name'), 'color': s('color'), 'method': s('method'),
            'sugar': n('sugar'), 'egg': n('egg'), 'fat': n('fat'),
            'liquid': n('liquid'), 'bp': n('bp')
        })
    bases = {a['id']: a for a in anchors if not a['id'].endswith('-home')}
    rows = []
    for a in anchors:
        base = bases[a['id'][:-5] if a['id'].endswith('-home') else a['id']]
        rows.append({
            **a, 'category': base['name'],
            'profile': 'home' if a['id'].endswith('-home') else 'standard',
            'kind': 'anchor-estimate'
        })
    return anchors, rows


def evaluate_leave_one_host_out(X, y, groups, make_estimator):
    """Skip a fold if its training side has lost any target class."""
    predictions = np.empty(len(y), dtype=object)
    evaluated = np.zeros(len(y), dtype=bool)
    skipped = []
    classes = set(y.tolist())
    for host in sorted(set(groups.tolist())):
        test = groups == host
        train = ~test
        missing = sorted(classes - set(y[train].tolist()))
        if missing:
            skipped.append({
                'host': host,
                'recipes': int(test.sum()),
                'missing_training_classes': missing
            })
            continue
        model = make_estimator(y[train]).fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
        evaluated[test] = True
    return predictions, evaluated, skipped


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=sorted(ESTIMATORS), default='kde')
    args = parser.parse_args()
    model_label, _ = ESTIMATORS[args.model]

    def estimator(labels):
        return build_svm(labels) if args.model == 'svm' else build_kde()

    anchors, anchor_rows = parse_anchors()
    base_by_name = {a['name']: a for a in anchors if not a['id'].endswith('-home')}
    data = json.loads((ROOT / 'data/recipes.json').read_text())['recipes']

    # Deduplicate the source set first, retaining flour identity in the key.
    seen = set()
    all_rows = []
    for r in data:
        key = (
            r['source']['url'], r['category'], r.get('flour'),
            *(r[k] for k in ['fat', 'egg', 'sugar', 'liquid', 'bp'])
        )
        if key not in seen:
            all_rows.append(r)
            seen.add(key)

    rows = [r for r in all_rows if eligible_flour(r)]
    if not rows:
        raise SystemExit('No recipes explicitly labeled 薄力粉; refusing to train on ambiguous flour types.')

    missing = sorted({r['category'] for r in all_rows} - set(base_by_name))
    if missing:
        raise SystemExit('Categories without an anchor in index.html: ' + ', '.join(missing))

    # Keep all source recipes as display points, but explicitly flag which
    # ones are eligible to enter training.
    public = [{
        'id': r['id'], 'category': r['category'], 'name': r.get('name'),
        'flour': r.get('flour'), 'trainingEligible': eligible_flour(r),
        'sugar': r['sugar'], 'egg': r['egg'], 'fat': r['fat'],
        'liquid': r['liquid'], 'bp': r['bp'],
        'method': r.get('method') or base_by_name[r['category']]['method'],
        'profile': r.get('profile') or 'home',
        'color': base_by_name[r['category']]['color'],
        'source': r['source'], 'kind': 'public-recipe'
    } for r in all_rows]

    X = np.array([[r[k] for k in FEATURES] for r in rows], dtype=float)
    y = np.array([r['category'] for r in rows])
    groups = np.array([urlparse(r['source']['url']).hostname for r in rows])
    pred, evaluated, skipped = evaluate_leave_one_host_out(X, y, groups, estimator)
    evaluated_count = int(evaluated.sum())
    correct = int((pred[evaluated] == y[evaluated]).sum()) if evaluated_count else 0
    report = {
        'model': model_label,
        'estimator': args.model,
        'features': FEATURES,
        'flour_filter': "explicit 薄力粉, or 小麦粉 in パウンドケーキ/ジェノワーズ/シフォンケーキ (registered cake-flour assumption)",
        'evaluation': 'leave-one-source-host-out; folds missing a target class in training are omitted',
        'observed_recipes': len(rows),
        'observed_per_category': {str(c): int((y == c).sum()) for c in sorted(set(y))},
        'evaluated_recipes': evaluated_count,
        'skipped_folds': skipped,
        'correct': correct if evaluated_count else None,
        'accuracy': float(correct / evaluated_count) if evaluated_count else None,
        'per_category': {
            str(c): {
                'count': int((evaluated & (y == c)).sum()),
                'correct': int((evaluated & (y == c) & (pred == y)).sum())
            } for c in sorted(set(y))
        },
        'evaluation_note': 'Very small, category-imbalanced sample; exploratory only, not a reliable performance estimate.'
    }

    # Final training: eligible public recipes plus separately labeled anchor estimates.
    Xall = np.vstack([X, [[r[k] for k in FEATURES] for r in anchor_rows]])
    yall = np.concatenate([y, [r['category'] for r in anchor_rows]])
    final = estimator(yall).fit(Xall, yall)

    domain_scale = np.array([110., 420., 400.])
    domain = {
        'kind': 'global-convex-hull',
        'scale': domain_scale.tolist(),
        'equations': np.round(ConvexHull(Xall / domain_scale).equations, 12).tolist(),
        'points': len(Xall)
    }
    axes = [list(range(0, 111, 5)), list(range(0, 421, 15)), list(range(0, 401, 20))]
    points = np.array([[f, e, w] for f in axes[0] for e in axes[1] for w in axes[2]])
    probs = final.predict_proba(points)
    support = None
    support_min = None
    if hasattr(final, 'log_total_density'):
        support = np.round(final.log_total_density(points), 3).tolist()
        support_min = float(final.log_total_density(Xall).min())

    out = {
        'domain': domain, 'support': support, 'supportMin': support_min,
        'model': report['model'], 'estimator': args.model, 'features': FEATURES,
        'classes': final.classes_.tolist(), 'axes': axes,
        'order': 'fat-major, egg, liquid, class',
        'probabilities': np.round(probs, 5).tolist(),
        'rows': public,
        'summary': {
            'publicRecipes': len(rows),
            'eligibleCategoryCounts': {str(c): int((y == c).sum()) for c in sorted(set(y))},
            'displayRecipes': len(all_rows),
            'excludedPublicRecipes': len(all_rows) - len(rows),
            'anchorEstimates': len(anchor_rows),
            'trainingTotal': len(rows) + len(anchor_rows),
            'anchorIds': [a['id'] for a in anchor_rows],
            'evaluation': report
        },
        'limits_note': 'The model uses only recipes explicitly labeled 薄力粉 plus estimated anchors. The public recipe sample is very small; scores describe category similarity, not measured baking outcomes or ingredient blend fractions.'
    }
    (ROOT / 'data/svm-field.js').write_text(
        '// Generated by python3 ml/train_continuous.py\n'
        'globalThis.SVM_FIELD = ' +
        json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ';\n'
    )
    (ROOT / 'ml/continuous-report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
