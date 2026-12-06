# tamazight-st — Traduction de la parole amazighe vers l'arabe standard

Traduction automatique **de bout en bout** de la parole amazighe (atlas, souss, rif) vers l'**arabe standard (MSA)**,
par réaffinage des meilleurs modèles d'un projet précédent (*tamazight-asr*) — **Whisper Small** et **MMS-1B** —
sur le corpus public [Tutlait v1](https://huggingface.co/datasets/Ma-OpenHub/Tutlait-v1) et un corpus complémentaire,
avec **augmentation de données audio**, et une **application Web Flask**.

> Les références de Tutlait sont des **traductions** arabes, pas des transcriptions : la tâche est une traduction de la
> parole (ST). La métrique principale est donc le **chrF** (après normalisation orthographique N2), et non le WER.

## Résultats

<!-- RESULTS:START -->
| Modèle | Expérience | chrF test Tutlait [IC 95 %] | BLEU | WER N2 | chrF test Drive | RTF CPU |
|---|---|---|---|---|---|---|
| Whisper Small | projet 1, tel quel | **14.8** [14.2 ; 15.5] | 0.5 | 115.1 % | 14.6 | 1.252 |
| Whisper Small | réaffiné + augmentation | **24.7** [23.5 ; 25.9] | 4.1 | 94.3 % | 20.0 | 1.272 |
| MMS-1B | projet 1, tel quel | **2.8** [2.5 ; 3.1] | 0.0 | 99.3 % | 1.9 | 1.347 |
| MMS-1B | réaffiné + augmentation | **6.5** [6.0 ; 7.1] | 0.0 | 98.1 % | 5.6 | 1.354 |

**Modèle retenu** (règle fixée avant les expériences : chrF N2 sur le test Tutlait) : **Whisper Small — Réaffiné + augmentation** — chrf_n2 le plus élevé sur le test Tutlait.
<!-- RESULTS:END -->

Le rapport scientifique complet (PDF) est dans [`reports/pdf/`](reports/pdf/) ; sources LaTeX dans [`reports/latex/`](reports/latex/).

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `src/data/` | Manifeste Tutlait + Drive, filtres, répartition à locuteurs disjoints, statistiques et figures |
| `src/preprocessing/` | Audio (16 kHz mono), normalisation arabe (N0/N1/N2, cible T), **augmentation** (vitesse, bruit blanc/rose, gain, décalage) |
| `src/models/`, `src/training/` | Construction de Whisper / MMS (adaptateur), collateurs, réaffinage avec reprise après coupure |
| `src/evaluation/` | WER/CER, BLEU/chrF, IC et tests appariés par bootstrap, comparaison et choix du meilleur modèle |
| `app/` | Application Flask (traduction, comparaison de modèles, API JSON) |
| `tests/` | Tests unitaires (pytest) |
| `results/` | Métriques (JSON), tableaux (CSV), figures (PNG) — les prédictions détaillées ne sont pas publiées |
| `reports/` | Rapport LaTeX (chiffres injectés automatiquement depuis `results/`) et PDF |
| `JOURNAL.md` | Journal des décisions (dont la règle de sélection fixée avant les expériences) et des incidents |

## Reproduire

```bash
git clone https://github.com/2sse32/tamazight-st.git && cd tamazight-st
pip install -r requirements.txt
python -m src.data.prepare                     # manifeste + statistiques (Tutlait est téléchargé depuis HF)
python run_all.py                              # p1 / aug (noaug retiré le 2026-12-06), reprise automatique (GPU)
python -m src.evaluation.compare               # comparaison, significativité, best_model.json
python reports/latex/scripts/export_results.py # macros LaTeX
cd reports/latex && latexmk -xelatex main.tex  # rapport
python -m pytest -q tests                      # tests
ASR_DEVICE=cpu python app/app.py               # application (http://localhost:5000)
```

Chemins à adapter dans `config.yaml` : `data.drive_dataset_dir` (corpus complémentaire, non publié) et
`init.project_dir` (modèles finaux du projet *tamazight-asr*, point de départ du réaffinage).

## Données, modèles et licences

- **Code** : licence MIT (voir `LICENSE`).
- **Tutlait v1** : CC-BY-4.0 — Chadi et al., 2026. Les voix sont des données biométriques : ne pas utiliser pour
  identifier, profiler ou cloner un locuteur. **Aucun audio n'est publié dans ce dépôt.**
- **Whisper** (OpenAI) : MIT. **MMS-1B-all** (Meta) : **CC-BY-NC-4.0, usage non commercial**.
- Les poids réaffinés ne sont pas inclus (taille) ; ils peuvent être reproduits avec `run_all.py`.

## Citation des données

```bibtex
@dataset{tutlait_v1_2026,
  title     = {Tutlait v1: Tamazight Speech with Arabic Translations},
  author    = {Mohamed-Amine Chadi and Ezzahra Ait El Arbi and Ismail Khayoub and Aymane Fadili and
               Yassine Ennhili and Jadjigua Bouali and Hanane Inhid and Mohammed Ameksa and Hajar Mousannif},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/Ma-OpenHub/Tutlait-v1}
}
```
