"""Replay residual and scaffold diagnostics using the archived ChEMBL scores."""
from pathlib import Path
import hashlib
import sys
import tarfile
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import SaltRemover
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from xgboost import XGBClassifier

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / d) for d in ('src', 'scripts')]
from probe_meta_band_v2_20261003 import evidence_features
from train_artifact_meta_ranker_20261003 import cap_one
from run_chembl_block_artifact_stress import choose_artifact_blocks, inject_artifact
from run_chembl_selection import block_array

out = root / 'reproducibility' / 'replay'
archive = root / 'data/archives/chemdep-cal-chembl-scores-clean.tar.gz'
models = root / 'data/conditional_sota_meta_ungated_fifth_20261003'
strip = SaltRemover.SaltRemover()
largest = rdMolStandardize.LargestFragmentChooser()
RDLogger.DisableLog('rdApp.warning')


def standardize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(smiles)
    mol = largest.choose(strip.StripMol(mol, dontRemoveEverything=True))
    new = Chem.MolToSmiles(mol, canonical=True)
    key = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(new))
    return new, key or new


def diagnostic(e, group, subset):
    """One-way random effects ICC(1) for unequal sizes; ordered-pair correlations."""
    sizes = group.map(group.value_counts()).to_numpy()
    keep = {'all': sizes >= 1, '2-4': (sizes >= 2) & (sizes <= 4), '5+': sizes >= 5}[subset]
    x = e[keep]
    _, inv, m = np.unique(group.to_numpy()[keep], return_inverse=True, return_counts=True)
    n, k = len(x), len(m)
    row = dict(size=subset, n=n, groups=k, repeated=int((m > 1).sum()))
    if n <= k or k < 2:
        return row
    sums = np.bincount(inv, weights=x)
    msb = np.sum(m * (sums/m - x.mean())**2)/(k-1)
    msw = np.sum((x - (sums/m)[inv])**2)/(n-k)
    n0 = (n - m @ m/n)/(k-1)
    row['icc'] = (msb-msw)/(msb+(n0-1)*msw)
    for key, weights, products in [
        ('within', m[inv]-1, sums @ sums - x @ x),
        ('between', n-m[inv], x.sum()**2 - sums @ sums)
    ]:
        mean = weights @ x / weights.sum()
        var = weights @ (x*x)/weights.sum() - mean**2
        row[key] = (products/weights.sum()-mean**2)/var if var > 0 else np.nan
    return row


def perturbations(test, base, index, target):
    yield -1, 0., 0., base
    start = 355700 + index*100000 + int(hashlib.sha256(target.encode()).hexdigest()[:12], 16)%1000000
    for rep in range(10):
        for f in (.2, .3):
            rng = np.random.default_rng(start + rep*10003 + int(f*10000))
            chosen = choose_artifact_blocks(test, artifact_block_col='murcko_scaffold', rng=rng,
                artifact_fraction=f, max_artifact_blocks=25, min_inactive_per_block=2)
            for b in (4., 6.):
                yield rep, f, b, inject_artifact(test, base, chosen,
                    artifact_block_col='murcko_scaffold', logit_boost=b)[0]


def run():
    residuals, grouping, selections = [], [], []
    cache = {}
    with tarfile.open(archive) as tf:
        files = sorted(x for x in tf.getnames() if '/chembl_meta_ungated_fifth' in x and x.endswith('_scores.csv'))
        assert len(files) == 50
        for seed in range(35501, 35506):
            model = XGBClassifier(n_jobs=1)
            model.load_model(models / f'meta_seed{seed}.model.json')
            model.set_params(n_jobs=1)
            ref = pd.read_csv(models / f'meta_seed{seed}.csv')
            ref = ref[ref.budget.eq(50)].set_index(['target','rep','fraction','boost','method']).hits.to_dict()
            for idx, file in enumerate(x for x in files if f'/seed{seed}/' in x):
                df = pd.read_csv(tf.extractfile(file))
                test = df[df.split.eq('testpool')].reset_index(drop=True)
                target = test.target_chembl_id.iloc[0]
                null = df.loc[df.split.eq('calibration') & df.label.eq(0), 'score'].to_numpy()
                base = test.score.to_numpy()
                labels = test.label.to_numpy()
                old = block_array(test, 'murcko_scaffold')
                ident = dict(target=target, seed=seed)
                for subset in ['all','2-4','5+']:
                    residuals.append({**ident, **diagnostic(labels-base, pd.Series(old), subset)})
                ids = tuple(zip(test.molecule_chembl_id, test.canonical_smiles, old))
                if target not in cache:
                    smi, new = map(np.asarray, zip(*(standardize(s) for s in test.canonical_smiles)))
                    cache[target] = ids, new
                    grouping.append(dict(target=target, n=len(old), multicomponent=sum('.' in s for s in test.canonical_smiles),
                        changed_smiles=int(sum(test.canonical_smiles != smi)), changed_key=int(sum(old != new)),
                        original=len(set(old)), standardized=len(set(new)),
                        changed_membership=int(np.any((old[:,None]==old) != (new[:,None]==new),axis=1).sum())))
                oldids, new = cache[target]
                assert ids == oldids
                for rep,f,b,s in perturbations(test,base,idx,target):
                    ranks = []
                    for blocks in (old,new):
                        if ranks and np.array_equal(new,old):
                            ranks.append(ranks[0])
                        else:
                            ranks.append(model.predict_proba(evidence_features(s,blocks,null))[:,1])
                    for method, (before,after) in [('score_cap1',(s,s)),('meta_calibration',ranks)]:
                        a = cap_one(before,old,50)
                        z = cap_one(after,new,50)
                        assert len(a) == len(z) == 50
                        hits = labels[a].sum()
                        archived = ref[target,rep,f,b,method] if rep >= 0 else np.nan
                        selections.append(dict(**ident, rep=rep, fraction=f, boost=b, method=method,
                            overlap=len(set(a)&set(z)), hits=hits, standardized_hits=labels[z].sum(),
                            archived_hits=archived))
            print('Checked',seed,flush=True)
    out.mkdir(exist_ok=True)
    for name,rows in [('residuals',residuals),('grouping',grouping),('selections',selections)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False,float_format='%.10g')


if __name__ == '__main__':
    run()
