"""
Expériences du projet tamazight-st. Chaque expérience part du MEILLEUR état du projet 1 (tamazight-asr) :
    p1    : modèle du projet 1 évalué tel quel sur les nouvelles données (référence) ;
    aug   : réaffinage sur Tutlait-v1 + clips Drive, avec augmentation audio et suréchantillonnage Drive ;
    noaug : même réaffinage sans augmentation ni suréchantillonnage (ablation).

Écrit results/metrics/<model>_<experiment>.json, les prédictions (CSV), l'historique et la courbe des pertes.

Usage (Colab, depuis la racine du projet) :
    from src.training.run import run_experiment
    run_experiment("whisper_small", "aug")
"""
from __future__ import annotations

import inspect
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.tutlait import build_subset, decode_16k, load_hf
from src.evaluation.metrics import all_metrics, bootstrap_ci, chrf_bootstrap_ci, per_utterance_counts
from src.inference.transcriber import Transcriber
from src.models import factory
from src.preprocessing.augment import Augmenter
from src.utils.config import EXPERIMENTS, MODEL_LABELS, get_paths, load_config
from src.utils.repro import (GpuPeak, count_parameters, dir_size_mb, environment_report, hardware_report,
                             pick_device, set_seed)

EVAL_SETS = ("test", "drive_test")


def save_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8")
    return path


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- modèle
def init_checkpoint(cfg: dict, key: str) -> Path:
    """Dossier du meilleur modèle du projet 1 (point de départ de toutes les expériences)."""
    p = Path(cfg["init"]["project_dir"]) / cfg["init"][key]
    if not p.exists():
        raise FileNotFoundError(f"Modèle du projet 1 introuvable : {p}")
    return p


def build_bundle(key: str, mcfg: dict, checkpoint: Path):
    """Whisper : dossier HF complet. MMS : modèle de base + adaptateur + vocabulaire du dossier `checkpoint`."""
    if mcfg["family"] == "whisper":
        return factory.build_whisper(mcfg["hf_id"], checkpoint=checkpoint)
    if mcfg["family"] == "mms":
        ck = Path(checkpoint)
        return factory.build_mms(mcfg["hf_id"], ck / "vocab_mms.json",
                                 adapter_file=ck / f"adapter.{factory.MMS_TARGET_LANG}.safetensors")
    raise ValueError(mcfg["family"])


def training_arguments(**kw):
    """Filtre les arguments selon la version de transformers installée (v4/v5)."""
    from transformers import TrainingArguments
    ok = inspect.signature(TrainingArguments.__init__).parameters
    dropped = sorted(k for k in kw if k not in ok)
    if dropped:
        print("[info] arguments non pris en charge par cette version de transformers, ignorés :", dropped)
    return TrainingArguments(**{k: v for k, v in kw.items() if k in ok})


# ----------------------------------------------------------------------------- durée cumulée (reprises)
def _timing_callback(out_dir: Path, mirror_dir: Path | None = None, keep_keys: set | None = None):
    """Mémorise la durée d'entraînement cumulée à chaque sauvegarde : une reprise après coupure de Colab
    repart de la valeur du dernier checkpoint au lieu de ne compter que la dernière session (défaut du projet 1).
    Si `mirror_dir` est donné (checkpoints locaux), chaque checkpoint complet est ensuite copié sur Drive."""
    from transformers import TrainerCallback

    class Timing(TrainerCallback):
        def __init__(self):
            self.t0, self.base = time.perf_counter(), 0.0

        def on_train_begin(self, args, state, control, **kw):
            ck = _last_checkpoint(out_dir)
            f = Path(ck) / "timing.json" if ck else None
            self.base = json.loads(f.read_text())["elapsed_s"] if f and f.exists() else 0.0
            self.t0 = time.perf_counter()

        def elapsed(self):
            return self.base + time.perf_counter() - self.t0

        def on_save(self, args, state, control, **kw):
            d = out_dir / f"checkpoint-{state.global_step}"
            if d.exists():
                (d / "timing.json").write_text(json.dumps({"elapsed_s": self.elapsed(), "step": state.global_step}))
                if mirror_dir is not None:
                    mirror_checkpoints(out_dir, mirror_dir, keep_keys)

    return Timing()


def _ck_step(p: Path) -> int:
    try:
        return int(p.name.split("-")[-1])
    except ValueError:
        return -1


def is_complete(ck: Path) -> bool:
    """Checkpoint utilisable pour une reprise : état, durée, poids et optimiseur présents."""
    ck = Path(ck)
    return (ck.is_dir() and (ck / "trainer_state.json").exists() and (ck / "timing.json").exists()
            and (ck / "optimizer.pt").exists() and any(ck.glob("*.safetensors")))


def _last_checkpoint(out_dir: Path):
    """Dernier checkpoint COMPLET (une coupure pendant l'écriture laisse un dossier partiel, ignoré)."""
    if not Path(out_dir).exists():
        return None
    cks = sorted((p for p in Path(out_dir).glob("checkpoint-*") if _ck_step(p) >= 0 and is_complete(p)), key=_ck_step)
    return str(cks[-1]) if cks else None


def _save_every_callback(n: int):
    """Sauvegarde supplémentaire tous les `n` pas (sans évaluation) : moins de calcul perdu en cas de coupure.
    Les évaluations (et donc le choix du meilleur checkpoint) restent tous les `eval_steps` pas."""
    from transformers import TrainerCallback

    class SaveEvery(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if n > 0 and state.global_step % n == 0:
                control.should_save = True
            return control

    return SaveEvery()


# --- Exclusion mutuelle avec la synchronisation Drive faite depuis le notebook (flush_and_unmount + mount) :
#     « drive_busy » = ce processus écrit sur Drive ; « flushing » = le notebook vide le cache vers Google Drive.
#     Chacun annonce d'abord sa présence puis vérifie l'autre fichier : jamais les deux à la fois.
def _flag(name: str) -> Path | None:
    lr_ = local_root()
    return lr_ / name if lr_ is not None else None


def drive_acquire(timeout_s: int = 1800):
    busy, flushing = _flag("drive_busy"), _flag("flushing")
    if busy is None:
        return
    busy.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        busy.write_text(str(time.time()))
        if not flushing.exists() or time.time() - t0 > timeout_s:
            return
        busy.unlink(missing_ok=True)
        time.sleep(5)


def drive_release():
    busy = _flag("drive_busy")
    if busy is not None:
        busy.unlink(missing_ok=True)


def mirror_checkpoints(local: Path, drive: Path, keep_keys: set | None = None):
    drive_acquire()
    try:
        _mirror_checkpoints(local, drive, keep_keys)
    finally:
        drive_release()


def _copy_checkpoint(src: Path, dst: Path, keep_keys: set | None):
    """Copie d'un checkpoint vers Drive. Si `keep_keys` est donné (MMS : seul l'adaptateur et lm_head sont entraînés),
    model.safetensors ne garde que ces tenseurs (~quelques dizaines de Mo au lieu de 3,7 Go) : les poids gelés sont
    identiques à ceux du modèle de départ, que build_bundle reconstruit. La reprise charge l'état avec
    strict=False (Trainer._load_from_checkpoint), donc un fichier partiel suffit."""
    if not keep_keys:
        shutil.copytree(src, dst)
        return
    from safetensors.torch import load_file, save_file
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name == "model.safetensors":
            sd = {k: v for k, v in load_file(str(f)).items() if k in keep_keys}
            save_file(sd, str(dst / f.name), metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy2(f, dst / f.name)
    (dst / "POIDS_PARTIELS.txt").write_text(
        f"model.safetensors ne contient que les {len(keep_keys)} tenseurs entraînés (adaptateur + lm_head) ; "
        "les autres poids sont ceux du modèle de départ (facebook/mms-1b-all + adaptateur du projet 1).\n",
        encoding="utf-8")


def _mirror_checkpoints(local: Path, drive: Path, keep_keys: set | None = None):
    """Copie sur Drive les checkpoints locaux complets absents de Drive (copie dans un dossier temporaire puis
    renommage : un checkpoint Drive est soit complet, soit absent). Les checkpoints Drive écartés par la rotation
    du Trainer (save_total_limit) sont retirés, comme lorsque le Trainer écrivait directement sur Drive ; un dossier
    Drive partiel portant le même nom est renommé (*.incomplet-<horodatage>), jamais supprimé.
    Une panne de Drive n'interrompt pas l'entraînement (message seulement)."""
    try:
        drive.mkdir(parents=True, exist_ok=True)
        keep = {p.name for p in local.glob("checkpoint-*") if is_complete(p)}
        for name in sorted(keep, key=lambda n: int(n.split("-")[-1])):
            dst = drive / name
            if is_complete(dst):
                continue
            if dst.exists():
                dst.rename(drive / f"{name}.incomplet-{time.strftime('%Y%m%d-%H%M%S')}")
            tmp = drive / f".tmp-{name}"
            if tmp.exists():
                shutil.rmtree(tmp)  # copie temporaire interrompue de ce même script
            _copy_checkpoint(local / name, tmp, keep_keys)
            tmp.rename(dst)
            print(f"[miroir] {name} copié sur Drive", flush=True)
            if _flag("mirror_done") is not None:  # signal pour la synchronisation automatique du notebook
                _flag("mirror_done").write_text(name)
        for p in drive.glob("checkpoint-*"):
            if p.name not in keep and _ck_step(p) >= 0 and is_complete(p) and keep:
                shutil.rmtree(p)
    except Exception as e:  # Drive démonté, quota... : l'entraînement continue en local
        print(f"[miroir] ÉCHEC de la copie vers Drive : {e!r}", flush=True)


def restore_from_drive(drive: Path, local: Path):
    """Au démarrage d'une nouvelle machine : recopie en local le dernier checkpoint Drive complet et le meilleur,
    en réécrivant le chemin best_model_checkpoint vers la copie locale."""
    if _last_checkpoint(local) or not _last_checkpoint(drive):
        return
    last = Path(_last_checkpoint(drive))
    state = json.loads((last / "trainer_state.json").read_text())
    names = {last.name}
    best = state.get("best_model_checkpoint")
    if best and is_complete(drive / Path(best).name):
        names.add(Path(best).name)
    local.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copytree(drive / n, local / n, dirs_exist_ok=True)
        f = local / n / "trainer_state.json"
        s = json.loads(f.read_text())
        if s.get("best_model_checkpoint"):
            s["best_model_checkpoint"] = str(local / Path(s["best_model_checkpoint"]).name)
        f.write_text(json.dumps(s, indent=2))
    print(f"[reprise] checkpoints restaurés depuis Drive : {sorted(names)}", flush=True)


def local_root() -> Path | None:
    """Disque local de la machine Colab (checkpoints et audio hors Drive). None hors Colab."""
    import os
    r = os.environ.get("ST_LOCAL_DIR", "/content/st_local")
    return Path(r) if Path("/content").exists() else None


# ----------------------------------------------------------------------------- entraînement
def train(bundle, key, exp, mcfg, cfg, ds_train, ds_val, P, device):
    from transformers import EarlyStoppingCallback, Trainer
    from src.training.collators import CTCCollator, WhisperCollator

    tcfg = cfg.get("training", {})
    aug = Augmenter.from_config(cfg.get("augmentation"), seed=cfg.get("seed", 42)) if exp == "aug" else None
    collator = (WhisperCollator(bundle.feature_extractor, bundle.tokenizer, bundle.prefix_ids, aug)
                if bundle.family == "whisper" else CTCCollator(bundle.feature_extractor, bundle.tokenizer, aug))
    eval_collator = (WhisperCollator(bundle.feature_extractor, bundle.tokenizer, bundle.prefix_ids)
                     if bundle.family == "whisper" else CTCCollator(bundle.feature_extractor, bundle.tokenizer))
    eval_steps = tcfg.get("eval_steps", 500)
    drive_dir = P.models / key / exp / "checkpoints"
    lr_ = local_root()
    if lr_ is not None:  # checkpoints écrits en local puis copiés sur Drive (une panne de Drive ne tue plus l'entraînement)
        out_dir = lr_ / "checkpoints" / key / exp
        restore_from_drive(drive_dir, out_dir)
    else:
        out_dir = drive_dir
    cuda = device == "cuda"
    args = training_arguments(
        output_dir=str(out_dir), per_device_train_batch_size=mcfg["batch"], per_device_eval_batch_size=mcfg["batch"],
        gradient_accumulation_steps=mcfg["grad_accum"], learning_rate=float(mcfg["lr"]),
        warmup_steps=tcfg.get("warmup_steps", 300), lr_scheduler_type="linear",
        max_steps=mcfg.get("max_steps") or -1, num_train_epochs=mcfg.get("epochs") or 3,
        eval_strategy="steps", save_strategy="steps", eval_steps=eval_steps, save_steps=eval_steps,
        logging_steps=max(1, eval_steps // 5), save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=bool(tcfg.get("fp16", True) and cuda), gradient_checkpointing=bool(mcfg.get("gradient_checkpointing")) and cuda,
        group_by_length=True, train_sampling_strategy="group_by_length",  # v4 / v5 de transformers
        length_column_name="length", remove_unused_columns=False, report_to=[],
        dataloader_num_workers=2, seed=cfg.get("seed", 42), use_cpu=not cuda)
    keep_keys = ({n for n, p in bundle.model.named_parameters() if p.requires_grad}
                 if mcfg.get("train_adapter_only") else None)  # MMS : seuls les poids entraînés sont copiés sur Drive
    timing = _timing_callback(out_dir, drive_dir if out_dir != drive_dir else None, keep_keys)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=tcfg.get("early_stopping_patience", 3)), timing]
    if tcfg.get("save_every_steps"):
        callbacks.insert(0, _save_every_callback(int(tcfg["save_every_steps"])))  # avant Timing (on_save)
    trainer = Trainer(model=bundle.model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                      data_collator=collator, callbacks=callbacks)
    # l'évaluation (perte de validation) ne doit jamais être augmentée
    trainer.get_eval_dataloader = _eval_loader_factory(trainer, eval_collator)
    resume = _last_checkpoint(out_dir)
    drive_release()  # pendant l'entraînement, seul le miroir écrit sur Drive (il reprend le verrou lui-même)
    try:
        with GpuPeak() as gp:
            res = trainer.train(resume_from_checkpoint=resume)
    finally:
        drive_acquire()
    best = trainer.state.best_model_checkpoint
    info = dict(train_time_h=timing.elapsed() / 3600, train_time_note="cumulée sur les reprises (timing.json)",
                resumed_from=resume, steps=int(trainer.state.global_step),
                best_step=int(best.rsplit("-", 1)[-1]) if best else None, gpu_peak_gb=gp.peak_gb,
                train_loss=float(res.training_loss), n_train_examples=len(ds_train), n_val_examples=len(ds_val),
                augmentation=cfg.get("augmentation") if exp == "aug" else None)
    hist = pd.DataFrame(trainer.state.log_history)
    hist.to_csv(P.metrics / f"{key}_{exp}_log_history.csv", index=False)
    plot_losses(hist, f"{MODEL_LABELS[key]} — {exp}", P.figures / f"loss_{key}_{exp}.png")
    return trainer.model, info


def _eval_loader_factory(trainer, collator):
    from torch.utils.data import DataLoader

    def get_eval_dataloader(eval_dataset=None):
        ds = eval_dataset if eval_dataset is not None else trainer.eval_dataset
        return DataLoader(ds, batch_size=trainer.args.per_device_eval_batch_size, collate_fn=collator,
                          num_workers=trainer.args.dataloader_num_workers, pin_memory=True)
    return get_eval_dataloader


def plot_losses(hist: pd.DataFrame, title: str, out: Path):
    from src.data.eda_plots import SPLIT_COLORS, _save, plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if "loss" in hist:
        h = hist.dropna(subset=["loss"])
        ax.plot(h["step"], h["loss"], color=SPLIT_COLORS["train"], lw=2, label="entraînement")
    if "eval_loss" in hist:
        h = hist.dropna(subset=["eval_loss"])
        ax.plot(h["step"], h["eval_loss"], color=SPLIT_COLORS["test"], lw=2, marker="o", ms=4, label="validation")
    ax.set_xlabel("Pas d'optimisation"); ax.set_ylabel("Perte")
    ax.set_title(f"Pertes — {title}", loc="left"); ax.legend()
    _save(fig, out)


def save_final(bundle, model, key, exp, init_dir: Path, P) -> Path:
    d = P.models / key / exp / "final"
    d.mkdir(parents=True, exist_ok=True)
    if key == "mms":
        factory.save_mms_adapter(model, d)
        shutil.copy(Path(init_dir) / "vocab_mms.json", d / "vocab_mms.json")
    else:
        model.save_pretrained(d)
        bundle.tokenizer.save_pretrained(d)
        bundle.feature_extractor.save_pretrained(d)
    return d


# ----------------------------------------------------------------------------- évaluation
def predict(tr: Transcriber, ds, batch_size: int):
    texts, total_t, total_audio = [], 0.0, 0.0
    for i in range(0, len(ds), batch_size):
        rows = ds.select(range(i, min(i + batch_size, len(ds))))
        waves = [decode_16k(a) for a in rows["audio"]]
        if tr.device == "cuda":
            tr._torch.cuda.synchronize()
        t0 = time.perf_counter()
        texts += tr.transcribe_batch(waves)
        if tr.device == "cuda":
            tr._torch.cuda.synchronize()
        total_t += time.perf_counter() - t0
        total_audio += sum(len(w) for w in waves) / 16000
    df = pd.DataFrame({c: ds[c] for c in ("uid", "origin", "accent", "speaker_id", "seen_text")})
    df["duration"] = ds["length"]
    df["reference"], df["hypothesis"] = ds["text"], texts
    return df, total_t, total_audio


def set_metrics(pred: pd.DataFrame, n_boot: int) -> dict:
    m = all_metrics(pred["reference"], pred["hypothesis"])
    for lvl in (1, 2):
        ew, nw, ec, nc = per_utterance_counts(pred["reference"], pred["hypothesis"], lvl)
        m[f"wer_n{lvl}_ci95"] = list(bootstrap_ci(ew, nw, n_boot))
        m[f"cer_n{lvl}_ci95"] = list(bootstrap_ci(ec, nc, n_boot))
    m["chrf_n2_ci95"] = list(chrf_bootstrap_ci(pred["reference"], pred["hypothesis"], 2, n_boot))
    words = pred["hypothesis"].fillna("").str.split().str.len()
    m.update(hyp_mean_words=float(words.mean()), hyp_empty=int((words == 0).sum()))
    return m


def cpu_rtf(bundle, ds, n):
    if n <= 0 or len(ds) == 0:
        return None
    tr = Transcriber(bundle, "cpu-rtf", device="cpu")
    sub = ds.select(range(min(n, len(ds))))
    waves = [decode_16k(a) for a in sub["audio"]]
    tr.transcribe(waves[0])  # échauffement
    t0 = time.perf_counter()
    for w in waves:
        tr.transcribe(w)
    return (time.perf_counter() - t0) / (sum(len(w) for w in waves) / 16000)


def localize_drive_audio(man: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Copie (une fois) les WAV du dossier Drive sur le disque local et y redirige les chemins du manifeste :
    l'entraînement ne lit plus l'audio à travers le montage Drive (qui peut se déconnecter)."""
    lr_ = local_root()
    src = Path(cfg["data"]["drive_dataset_dir"])
    if lr_ is None or not (src / "audio").exists():
        return man
    dst = lr_ / "drive_audio"
    shutil.copytree(src / "audio", dst, dirs_exist_ok=True)
    man = man.copy()
    pre = str(src / "audio")
    m = man["path"].str.startswith(pre)
    man.loc[m, "path"] = [str(dst) + p[len(pre):] for p in man.loc[m, "path"]]
    missing = [p for p in man.loc[m & man["keep"], "path"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} fichiers audio absents après copie locale, ex. {missing[0]}")
    return man


# ----------------------------------------------------------------------------- point d'entrée
def run_experiment(key: str, exp: str = "aug", device: str = "auto", hf_cache: str = "/content/hf") -> dict:
    assert exp in EXPERIMENTS, exp
    drive_acquire()  # toutes les lectures/écritures Drive de l'expérience se font sous verrou
    try:
        return _run_experiment(key, exp, device, hf_cache)
    finally:
        drive_release()


def _run_experiment(key: str, exp: str, device: str, hf_cache: str) -> dict:
    cfg = load_config()
    mcfg, ecfg = cfg["models"][key], cfg.get("evaluation", {})
    P = get_paths().ensure()
    set_seed(cfg.get("seed", 42))
    device = pick_device(device)
    man = pd.read_csv(P.processed / "manifest.csv", keep_default_na=False,
                      dtype={"keep": bool, "seen_text": bool, "verified": bool})
    man = localize_drive_audio(man, cfg)
    raw = load_hf(cfg["data"]["hf_dataset"], cache_dir=hf_cache)
    eval_sets = {s: build_subset(raw, man, s) for s in EVAL_SETS}

    init_dir = init_checkpoint(cfg, key)
    bundle = build_bundle(key, mcfg, init_dir)
    info = {"init_checkpoint": str(init_dir)}
    if exp != "p1":
        over = cfg["data"].get("drive_oversample", 1) if exp == "aug" else 1
        ds_train = build_subset(raw, man, "train", oversample_drive=over)
        ds_val = build_subset(raw, man, "validation")
        model, tinfo = train(bundle, key, exp, mcfg, cfg, ds_train, ds_val, P, device)
        bundle.model = model
        final = save_final(bundle, model, key, exp, init_dir, P)
        info.update(tinfo, checkpoint=str(final.relative_to(P.root)), size_mb=dir_size_mb(final),
                    drive_oversample=over)

    total_m, trained_m = count_parameters(bundle.model)
    tr = Transcriber(bundle, MODEL_LABELS[key], device=device)
    sets = {}
    with GpuPeak() as gp:
        for name, ds in eval_sets.items():
            pred, t, a = predict(tr, ds, ecfg.get("batch_size", 16))
            pred.to_csv(P.predictions / f"{key}_{exp}_{name}.csv", index=False)
            sets[name] = dict(set_metrics(pred, ecfg.get("bootstrap_resamples", 1000)),
                              rtf_gpu=t / a if (a and device == "cuda") else None, infer_s=t, audio_s=a)
    tr.b.model.to("cpu")
    rtf = cpu_rtf(bundle, eval_sets["test"], ecfg.get("cpu_rtf_samples", 30))
    res = dict(model=key, label=MODEL_LABELS[key], experiment=exp, status="terminé", sets=sets,
               rtf_cpu=rtf, eval_gpu_peak_gb=gp.peak_gb, params_total_m=total_m,
               params_trained_m=trained_m if exp != "p1" else 0.0, device=device, config=mcfg,
               environment=environment_report(), hardware=hardware_report(), **info)
    save_json(res, P.metrics / f"{key}_{exp}.json")
    save_json(hardware_report(), P.metrics / "hardware.json")
    save_json(environment_report(), P.metrics / "environment.json")
    t = sets["test"]
    print(json.dumps(dict(model=key, exp=exp, wer_n2=t["wer_n2"], cer_n2=t["cer_n2"], bleu_n2=t["bleu_n2"],
                          chrf_n2=t["chrf_n2"], drive_chrf_n2=sets["drive_test"]["chrf_n2"]), ensure_ascii=False))
    return res
