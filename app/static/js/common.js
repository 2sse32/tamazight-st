/* Utilitaires partagés : conversion audio -> WAV 16 kHz mono, enregistrement micro, erreurs. */
"use strict";

const AZ = {
  TARGET_SR: 16000,

  /** Encode un Float32Array mono en WAV PCM 16 bits. */
  encodeWav(samples, sr) {
    const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
    const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
    v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data");
    v.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  },

  /** Décode n'importe quel Blob audio lisible par le navigateur et le convertit en WAV 16 kHz mono. */
  async toWav16k(blob) {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
    ctx.close();
    const len = Math.ceil(decoded.duration * AZ.TARGET_SR);
    const off = new OfflineAudioContext(1, len, AZ.TARGET_SR);
    const src = off.createBufferSource(); src.buffer = decoded; src.connect(off.destination); src.start();
    const rendered = await off.startRendering();
    return AZ.encodeWav(rendered.getChannelData(0), AZ.TARGET_SR);
  },

  /** Enregistreur micro : start() / stop() -> Promise<Blob WAV 16 kHz>. */
  recorder() {
    let mr, chunks = [], stream;
    return {
      async start() {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        chunks = []; mr = new MediaRecorder(stream);
        mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
        mr.start();
      },
      stop() {
        return new Promise((resolve, reject) => {
          mr.onstop = async () => {
            stream.getTracks().forEach((t) => t.stop());
            try { resolve(await AZ.toWav16k(new Blob(chunks, { type: mr.mimeType }))); } catch (e) { reject(e); }
          };
          mr.stop();
        });
      },
    };
  },

  showError(el, msg) { el.textContent = msg; el.classList.remove("d-none"); },
  hideError(el) { el.classList.add("d-none"); },

  async postForm(url, form) {
    let r;
    try { r = await fetch(url, { method: "POST", body: form }); }
    catch { throw new Error("Impossible de joindre le serveur."); }
    let data = {};
    try { data = await r.json(); } catch { /* réponse non JSON */ }
    if (!r.ok) throw new Error(data.error || `Erreur ${r.status}`);
    return data;
  },
};
