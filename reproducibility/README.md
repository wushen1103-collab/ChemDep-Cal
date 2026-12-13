# ChemDep-Cal reproducibility guide

Run the commands below in a fresh Python environment. The frozen inputs and original selector code are from [revision ffb2cb7](https://github.com/wushen1103-collab/ChemDep-Cal/tree/ffb2cb773d9262d90b57a95e99391278159e3a58). Use the checkout containing this guide; the earlier revision predates the diagnostics.

## Versioned inputs and checks

    git clone https://github.com/wushen1103-collab/ChemDep-Cal.git
    cd ChemDep-Cal
    python -m pip install -r reproducibility/requirements.txt
    python tests/verify_fifth.py
    python tests/audit_eighth_fixed_fusion.py
    python tests/audit_natural_fixed_fusion.py
    python reproducibility/diagnostics.py

The last command reads the archive in place without retraining and writes three CSVs to `reproducibility/replay/`. Compare them with the stored results in `reproducibility/`. Use Python 3.13.5 for the diagnostic environment. The historical model-fitting environment was Python 3.10.20 with NumPy 2.2.6, pandas 2.3.3, XGBoost 3.2.0 and RDKit 2026.3.5. For upstream downloads and optional models, see the project requirements and README. The pinned requirements here cover the diagnostics and three audits, not every optional baseline.

Archive: data/archives/chemdep-cal-chembl-scores-clean.tar.gz
SHA-256: d1f52e4942ea668d272392865ecda81ffd4fef45a1415249af3874dd6bb11d69

## Input inventory

- ChEMBL: https://www.ebi.ac.uk/chembl/ . The fixed scored panels in the archive identify the snapshot used in this analysis. Use them instead of live API calls for replay. Eligibility and partition counts are in Tables S6, S7 and the repository result index. The five scorer seeds are 35501-35505 (ten targets) and 35801-35805 (30 targets). Use 355700 and 358700 as the respective perturbation base seeds. The original augmentation and model seeds are 852026 and 862026.
- MoleculeNet: https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/ . The repository script build_public_moleculenet_panels.py downloads bace.csv, BBBP.csv, clintox.csv.gz and HIV.csv. The five panel identifiers use 3500-3504. The README describes the full 60-panel build with base scoring seed 3600; only the 20 scaffold-disjoint panels enter the comparison.
- WelQrate: https://huggingface.co/datasets/scikit-fingerprints/litmus/tree/10c6bd4d8d6bd0116929239864d6bbddb4e46ab0/welqrate . See Table S19 and the download_litmus_welqrate_20261004.py script. Retain the supplied split indices.
- PubChem: https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/ . Use the numerical assay identifiers and readouts in the sections accompanying Tables S20-S22 and S25. The download_pubchem_primary_20261004.py script builds the per-assay CSV requests.
- MF-PCBA: https://github.com/JoshuaHesse/DataValuationPlatform at 604b8f0769ebe5902336fcf4113962f8f179e88f. Use the training and validation files accepted by prepare_mfpcba_twenty_20261004.py; the fixed exclusions and eligibility rules are in the section accompanying Table S23.
- The code is [MIT-licensed](../LICENSE). ChEMBL records remain subject to CC BY-SA 3.0. Other third-party records retain their respective provider terms.

## Results and figure data

Table 1 describes the study design. For Table 2 use the fifth-cohort audit and source_tables/fifth_primary. For Table 3 use source_tables/pr_revision_20261003/qa_recomputed/target_means.csv, original mechanism, budget 50. For Table 4 the eighth-cohort audit joins all seven selectors by target, scorer seed, replicate, fraction and boost. The natural fusion audit verifies Table S33. All three audits operate on stored results, independently of model inference. See RESULT_INDEX.md in the checkout for further mappings.

Figure 1 illustrates the method. The figure_data directory supplies the numerical inputs for all eight data figures. Fig02 contains target means; Fig03_S1 contains paired gains by target and condition. For Fig04 use regime=unseen, budget=50 and subtract score_cap1 from full within target and mechanism. Fig05 provides hit and FDP contrasts. FigS2, FigS3 and FigS4 contain seed pairs, fourth-cohort target pairs and timing records. In source tables, meta_calibration or full denotes ChemDep-Cal, minp_score_fill the filled block control and weighted_bh_cap1_fill the filled weighted control.

## Diagnostics and interpretation

- residuals.csv: for Table S34, group size=all by target and average ICC, within and between over seeds. For size-stratified means, use the 2-4 or 5+ rows and average equally over targets. ICC uses all observations in the stratum. Pair correlations exclude self-pairs and count both directions.
- grouping.csv: counts are compound-target records once per target, not five times across scorer seeds. Membership changes compare equivalence classes, not string identity.
- selections.csv: rep=-1 denotes unperturbed scores. The remaining 2,000 cells per method retain the original perturbation settings. Compare overlap, hits and standardized_hits within the same run. No input/label changes or model refitting are made between the two groupings.
- The historical result cells reproduce 44.4445 and 42.1225 hits. On the Windows diagnostic run 61 of 2,000 ChemDep-Cal cells differed from the archived hit counts (44.4380 vs 44.4445 on average); all 2,000 score cap-1 counts matched. The cause has not been isolated. Both groupings yielded the same sets in all 4,100 paired comparisons. The archived_hits column is for verification only and never enters ranking.
