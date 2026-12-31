# Third-party notices and attribution

The project license does not replace upstream licenses. This notice records
the roles and attribution sources of external datasets and software dependencies.

| Resource | Role | Redistribution / attribution |
| --- | --- | --- |
| AmpHGT | Published supervised train/validation/NCAA-test split | CSVs redistributed with CC BY 4.0 attribution in `splits/ATTRIBUTION.md`; DOI 10.5281/zenodo.15448626 |
| ESM-2 / fair-esm | Upstream sequence encoder and loader | Upstream weights not redistributed; model ID `esm2_t33_650M_UR50D`; upstream project https://github.com/facebookresearch/esm |
| Chemprop | Chemical message-passing implementation | External dependency, not vendored; recorded runtime 2.2.1; https://github.com/chemprop/chemprop |
| CheMeleon | Descriptor-based pretraining objective/architecture | MIT upstream implementation; DOI 10.5281/zenodo.16821655; see `model/pretraining/03_chemeleon_pretrain.py` |
| CheMeleon control | Upstream pretrained message-passing weights obtained separately | Zenodo record 15460715; downloaded separately as described in `controls/README.md` |
| COCONUT | External natural-products pretraining corpus | Cleaned 688,379-structure list and descriptor cache not redistributed |

PepMod's five seed checkpoints and reduced COCONUT encoder retain the existing
MIT release declaration. Project-authored predictions, screening outputs
and documentation retain the CC BY 4.0 declaration in `DATA_LICENSE.md`.

When citing PepMod, please reference the companion manuscript and this
repository release (v1.0.0) rather than upstream dependency citations.
