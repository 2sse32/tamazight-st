# JOURNAL — tamazight-st (traduction parole amazighe → arabe, suite de tamazight-asr)

Règles reprises du projet 1 : aucun chiffre inventé (tout vient de results/), aucune suppression de données ou de
checkpoints sans accord, pas de mode SMOKE_TEST pour produire des résultats, toute erreur corrigée et expliquée ici.

## 2026-12-05 — Démarrage et décisions (prises AVANT toute expérience)

**Demande** : nouvelles données (Tutlait-v1 sur Hugging Face + dossier Drive `Tutlite_audio_new_v2`), augmentation,
réaffinage à partir des meilleurs modèles du projet 1 (l'utilisateur a choisi : **les deux**, MMS-1B et Whisper Small),
application, dépôt GitHub public, rapport scientifique d'environ 50 pages. Nouveau dossier Drive : `tamazight-st/`.

**Données constatées**
- Tutlait-v1 (CC-BY-4.0) : 13 384 clips, ~20,9 h, 118 locuteurs ; partitions officielles à locuteurs disjoints.
  La fiche précise que `text` est une **traduction** arabe (MSA), pas une transcription → tâche de traduction de la parole.
- Drive : 635 clips WAV 16 kHz, 13 locuteurs (souss 286, rif 231, atlas 118), 359 « validated » et 276 « draft ».
  spk_059 et spk_060 existent aussi dans le train Tutlait ; **spk_058 est dans le test officiel Tutlait**.
- 224 des 563 phrases distinctes du test Tutlait figurent aussi dans son train (locuteurs différents).

**Décisions**
1. Filtrage 1–30 s (recommandation de la fiche ; limite Whisper).
2. Cible d'entraînement « T » = N1 + suppression des diacritiques (vocalisation irrégulière dans Tutlait). Pour MMS on garde le
   vocabulaire du projet 1 (43 symboles) afin de repartir de son adaptateur : les clips d'entraînement contenant des
   caractères hors vocabulaire (latin, chiffres, tifinagh) sont exclus de l'entraînement (pas de l'évaluation).
3. Clips Drive répartis **par locuteur** : test Drive = src_6452b090, src_1771c501, src_aa0ce127, src_d0c2d402, src_e06784dc
   (validés, couvrant les 3 variétés) + spk_058 (exclu de l'entraînement pour éviter une fuite vers le test Tutlait).
   Les autres clips Drive vont à l'entraînement.
4. Augmentation à la volée (entraînement seulement), p = 0,6 : vitesse 0,9–1,1, bruit blanc/rose SNR 10–30 dB,
   gain ±6 dB, décalage ≤ 0,3 s ; clips Drive suréchantillonnés ×3 (chaque copie reçoit une augmentation différente).
5. Expériences : `p1` (modèle du projet 1 tel quel), `aug` (réaffinage + augmentation), `noaug` (ablation, Whisper Small).
6. **Règle de sélection fixée avant les résultats** : chrF après normalisation N2 sur le test Tutlait (le projet 1 a montré
   que le WER favorise les sorties très courtes sur une tâche de traduction). En cas d'IC à 95 % chevauchants :
   WER N2, puis RTF CPU. WER/CER/BLEU restent rapportés.
7. Durée d'entraînement cumulée sur les reprises (timing.json dans chaque checkpoint) — corrige un défaut du projet 1.

**Préparation exécutée** (`python -m src.data.prepare`) : 14 019 clips, 12 980 retenus ; exclus : 699 (durée), 340
(caractères hors vocabulaire, entraînement). Locuteurs partagés train/éval : 0 / 0 / 0. Train 11 459 clips (18,68 h,
dont 349 Drive), validation 644, test Tutlait 598, test Drive 279. Vérification du pipeline : 0 [UNK] pour MMS,
étiquettes Whisper correctes.

## 2026-12-05 23:45 — Premier passage de run_all.py
- whisper_small/p1 terminé (chiffres dans results/metrics/whisper_small_p1.json).
- **Erreur** mms/p1 : `torch.OutOfMemoryError` pendant l'évaluation (lots de 16 clips jusqu'à 30 s, MMS-1B en fp32, et mémoire
  encore tenue par Whisper dans le même processus). **Correction** : (1) run_all.py lance chaque expérience dans un
  processus séparé (mémoire GPU libérée entre expériences, `expandable_segments:True`) ; (2) évaluation CTC en lots de 4
  (`evaluation.batch_size_ctc`). File arrêtée puis relancée ; whisper_small/p1 est sauté (déjà terminé).

## 2026-12-06 ~00:10 — Avancement
- mms/p1 terminé après correction (évaluation en lots de 4, processus séparé).
- whisper_small/aug en cours (≈ 5 s/pas ; 4 000 pas au plus, arrêt anticipé patience 3).
- Code ajouté : src/evaluation/compare.py (règle de sélection, ventilations, bootstrap apparié chrF/WER),
  reports/latex/scripts/export_results.py (macros \resval), app adaptée (clés <modèle>/<expérience>, chrF dans la
  comparaison), tests (42 passent), README, LICENSE (MIT), .gitignore (aucun audio, modèle ni prédiction détaillée publié).
- Rapport : ch1–5, ch7 et annexes rédigés ; ch6, conclusion et résumés attendent les résultats. Compilation XeLaTeX sur
  Colab : 46 pages, 0 référence indéfinie.

- 2026-12-06 02:54 — Incident : le runtime Colab a été réinitialisé pendant whisper_small/aug (dernier checkpoint sur Drive : pas 1000, eval_loss 1,683, 5040 s cumulées). Drive remonté, jiwer/sacrebleu réinstallés, run_all relancé : reprise automatique depuis checkpoint-1000 (temps cumulé conservé via timing.json).

- 2026-12-06 06:22 — Nouvelle réinitialisation du runtime pendant whisper_small/aug (dernier checkpoint : pas 1500, eval_loss 1,530, 7723 s cumulées). Relance avec reprise depuis checkpoint-1500.

- 2026-12-06 10:21 — Incident (cause trouvée) : vers 07:56 le MONTAGE DRIVE s'est déconnecté pendant l'écriture de checkpoint-2500 (~3 Go) ; l'entraînement a continué mais ne pouvait plus lire l'audio Drive (« Fichier introuvable ») → plantage à 09:02 (code -11), puis réinitialisation de la machine. checkpoint-2500 partiel (sans poids ni optimiseur) renommé checkpoint-2500.incomplet-* (non supprimé). checkpoint-2000 complet mais sans timing.json : durée cumulée reconstruite = 7722,7 s (ckpt-1500) + 44:43 (tqdm de la session) = 10405,7 s (champ « source » dans le fichier). Correctifs (src/training/run.py, run_all.py ; anciennes versions dans backups/) : checkpoints écrits sur le disque local puis copiés sur Drive (copie temporaire + renommage, échec de Drive non bloquant) ; reprise uniquement depuis un checkpoint complet ; audio Drive copié en local ; journal run_all tolérant aux pannes de Drive. Hyperparamètres inchangés.

- 2026-12-06 13:15 — whisper_small/aug terminé (4000 pas, meilleur eval_loss 1,366 au pas 4000). Constat de l'utilisateur : checkpoints et modèle final invisibles sur Google Drive. Cause : le montage Drive de Colab écrit dans un cache local et téléverse en arrière-plan ; plusieurs Go étaient en attente. Correctif : file arrêtée (mms/aug venait de démarrer), drive.flush_and_unmount() (118 s), remontage, relance de la file. Désormais un flush est fait après chaque expérience.

- 2026-12-06 13:48 — DÉCISION DE L'UTILISATEUR : l'ablation whisper_small/noaug est abandonnée (manque de temps, ~5 h 30 de GPU). Retirée de JOBS dans run_all.py (ancienne version dans backups/). Le processus run_all a été arrêté ; l'expérience mms/aug en cours continue seule (même processus). Conséquence pour l'analyse : la comparaison aug vs p1 mesure l'effet COMBINÉ du réaffinage sur Tutlait+Drive et de l'augmentation ; l'effet propre de l'augmentation n'est pas isolé. Le rapport le signalera comme limite.

- 2026-12-06 13:55 — Demande de l'utilisateur : checkpoint tous les 300 pas, copié sur Drive sans intervention. Ajouts : training.save_every_steps=300 (sauvegarde sans évaluation ; évaluations et choix du meilleur modèle inchangés, tous les 500 pas) ; verrou drive_busy/flushing entre l'entraînement et le notebook ; fil « drive_sync » dans le notebook qui fait flush_and_unmount + mount après chaque copie de checkpoint. mms/aug est arrêté automatiquement juste après checkpoint-500 puis relancé (reprise depuis checkpoint-500) pour charger ce code.

- 2026-12-06 14:22 — La synchronisation forcée (flush_and_unmount) lancée à 13:56 n'avait pas fini après 24 min, Drive démonté pendant tout ce temps (copie de checkpoint-500 refusée proprement grâce au fichier de garde). Flush arrêté, Drive remonté ; le téléversement en attente continue en arrière-plan (cache Drive conservé). Flush automatique DÉSACTIVÉ (trop long, bloque le Drive). mms/aug arrêté au pas ~535 et relancé avec le nouveau code depuis checkpoint-500 local (eval_loss 2,8364) : checkpoints tous les 300 pas, copiés sur Drive par le miroir.

- 2026-12-06 17:00 — Constat de l'utilisateur : checkpoint-1200 et -1500 de mms/aug absents de Google Drive. Vérifié dans la base du client Drive : identifiants « local-* » (jamais téléversés), 76 opérations en attente ; le téléversement (~2 Mo/s) ne suit pas des checkpoints de 3,7 Go toutes les 300 étapes. Correctif : pour MMS, la copie Drive ne garde dans model.safetensors que les 290 tenseurs entraînés (adaptateur + lm_head), 26 Mo au lieu de 3,7 Go (fichier POIDS_PARTIELS.txt) ; la copie locale reste complète ; la reprise charge l'état avec strict=False (vérifié dans transformers 5.24). mms/aug relancé automatiquement juste après checkpoint-1800.

- 2026-12-06 17:06 — Correction : les lignes « flush OK » de st_local/sync.log à 15:58 et 16:34 sont trompeuses (flush désactivé depuis 14:22 : fonction remplacée par une fonction vide) ; rien n'a été forcé vers Google Drive. Le fil drive_sync du notebook est désormais neutralisé.

- 2026-12-06 17:12 — mms/aug arrêté après checkpoint-1800 (local) ; run_all l'a relancé lui-même (essai 2, nouveau code). Le script de surveillance a été arrêté pour éviter un second run_all en double.

- 2026-12-06 17:44 — BOGUE dans le correctif précédent : la condition « bundle.family == 'mms' » n'était jamais vraie (la famille de MMS est « ctc ») ; checkpoint-1800 et -2000 ont donc été copiés en entier (3,7 Go). Condition remplacée par mcfg['train_adapter_only'] (vrai pour MMS seulement). mms/aug arrêté et relancé depuis checkpoint-2000 local (eval_loss 2,7109, meilleur).

## 2026-12-06 20:10 UTC — Fin des entraînements et sélection
- mms/aug terminé à 20:05 (3040 pas, 8 époques, sans arrêt anticipé ; meilleur pas = 3040, eval_loss 2.6675). Durée cumulée 6.47 h (timing.json, reprises incluses).
- models/mms/aug/final = adaptateur seul (adapter.shi_ar.safetensors 8.9 Mo + vocab_mms.json), copié sur Drive.
- Test Tutlait : chrF N2 6.51 [5.96 ; 7.14], WER N2 0.981 ; test Drive : chrF N2 5.58. Sorties très courtes (3.58 mots en moyenne, 22 vides) : MMS reste très faible en traduction directe.
- compare.py : modèle retenu = whisper_small/aug (chrF N2 24.65, règle fixée avant les expériences). Classement : whisper_small/aug > whisper_small/p1 > mms/aug > mms/p1.
- export_results.py : 322 valeurs exportées vers reports/latex ; update_readme.py exécuté.

## 2026-12-06 20:30 UTC — Rapport
- Rédigés : ch6_resultats (déroulement, incidents, résultats, significativité, sélection, coût, analyses, discussion, limites), conclusion, résumés FR/EN. Tous les chiffres via \resval (results_macros.tex généré depuis results/).
- ch4 et ch1 : l'ablation noaug est signalée « prévue, non réalisée » (décision du commanditaire) ; README mis à jour.
- preamble.tex : \restable passe les tableaux dans adjustbox (max width=\linewidth) ; 5 tableaux débordaient jusqu'à 158 pt.
- Compilation XeLaTeX (latexmk) sur Colab : 58 pages, aucune erreur, aucune valeur [n.d.]. PDF : reports/pdf/rapport_tamazight_st.pdf.
- Restent à compléter par l'auteur : page de titre (noms), remerciements, captures de l'application (ch7), vérification bibliographique avant soutenance (ch2).
