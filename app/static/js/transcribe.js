"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const fileInput = $("fileInput"), player = $("player"), go = $("goBtn"), spin = $("spin"), err = $("err");
  const out = $("out"), meta = $("meta"), copyBtn = $("copyBtn"), dlBtn = $("dlBtn");
  const recBtn = $("recBtn"), recTime = $("recTime"), modelSel = $("model"), lic = $("licenseNote");
  let audioBlob = null, audioName = "audio.wav", rec = null, timer = null, lastText = "";

  const updateLicense = () => { lic.textContent = modelSel.selectedOptions[0]?.dataset.license || ""; };
  modelSel.addEventListener("change", updateLicense); updateLicense();

  const setAudio = (blob, name) => {
    audioBlob = blob; audioName = name;
    player.src = URL.createObjectURL(blob); player.classList.remove("d-none");
    go.disabled = !modelSel.value;
    AZ.hideError(err);
  };

  fileInput.addEventListener("change", () => { const f = fileInput.files[0]; if (f) setAudio(f, f.name); });

  recBtn.addEventListener("click", async () => {
    if (!rec) {
      try {
        rec = AZ.recorder(); await rec.start();
        recBtn.classList.add("recording"); recBtn.lastChild.textContent = " Arrêter";
        const t0 = Date.now();
        timer = setInterval(() => {
          const s = Math.floor((Date.now() - t0) / 1000);
          recTime.textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
        }, 250);
      } catch (e) { rec = null; AZ.showError(err, "Micro inaccessible : " + e.message); }
    } else {
      clearInterval(timer); recBtn.classList.remove("recording"); recBtn.lastChild.textContent = " Démarrer";
      try { setAudio(await rec.stop(), "enregistrement.wav"); }
      catch (e) { AZ.showError(err, "Conversion de l'enregistrement impossible : " + e.message); }
      rec = null;
    }
  });

  go.addEventListener("click", async () => {
    if (!audioBlob) return;
    go.disabled = true; spin.classList.remove("d-none"); AZ.hideError(err);
    out.innerHTML = '<span class="placeholder-text" dir="ltr">Transcription en cours…</span>';
    const form = new FormData();
    form.append("audio", audioBlob, audioName); form.append("model", modelSel.value);
    try {
      const d = await AZ.postForm("/api/transcribe", form);
      lastText = d.text || "";
      out.textContent = lastText || "—";
      meta.innerHTML = `<span>Modèle : <strong>${d.model_label}</strong></span>
        <span>Temps d'inférence : <strong>${d.inference_time_s.toFixed(2)} s</strong></span>
        <span>Durée audio : <strong>${d.audio_duration_s.toFixed(1)} s</strong></span>
        <span>Périphérique : <strong>${d.device.toUpperCase()}</strong></span>`;
      copyBtn.disabled = dlBtn.disabled = !lastText;
    } catch (e) {
      out.innerHTML = '<span class="placeholder-text" dir="ltr">Le texte apparaîtra ici.</span>';
      AZ.showError(err, e.message);
    } finally { go.disabled = false; spin.classList.add("d-none"); }
  });

  copyBtn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(lastText); copyBtn.textContent = "Copié ✓"; }
    catch { copyBtn.textContent = "Copie impossible"; }
    setTimeout(() => (copyBtn.textContent = "Copier"), 1500);
  });

  dlBtn.addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lastText], { type: "text/plain;charset=utf-8" }));
    a.download = "transcription.txt"; a.click(); URL.revokeObjectURL(a.href);
  });
})();
