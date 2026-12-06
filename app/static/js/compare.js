"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const fileInput = $("fileInput"), player = $("player"), go = $("goBtn"), spin = $("spin"), err = $("err");
  const ref = $("reference"), tbl = $("tbl"), note = $("note");
  let file = null;

  fileInput.addEventListener("change", () => {
    file = fileInput.files[0] || null;
    if (file) { player.src = URL.createObjectURL(file); player.classList.remove("d-none"); }
    go.disabled = !file; AZ.hideError(err);
  });

  /** Plus longue sous-séquence commune de mots : indices de b appariés à a. */
  const lcsMatched = (a, b) => {
    const n = a.length, m = b.length, dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    const matched = new Set(); let i = 0, j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) { matched.add(j); i++; j++; } else if (dp[i + 1][j] >= dp[i][j + 1]) i++; else j++;
    }
    return matched;
  };
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = (x) => (x == null ? "—" : (100 * x).toFixed(1) + " %");

  go.addEventListener("click", async () => {
    if (!file) return;
    go.disabled = true; spin.classList.remove("d-none"); AZ.hideError(err);
    const form = new FormData(); form.append("audio", file, file.name); form.append("reference", ref.value);
    try {
      const d = await AZ.postForm("/api/compare", form);
      const base = (d.results[0]?.text || "").split(/\s+/).filter(Boolean);
      const body = tbl.querySelector("tbody"); body.innerHTML = "";
      tbl.querySelectorAll(".col-metrics").forEach((th) => th.classList.toggle("d-none", !d.reference_provided));
      d.results.forEach((r, k) => {
        const words = (r.text || "").split(/\s+/).filter(Boolean);
        const matched = k === 0 ? new Set(words.map((_, i) => i)) : lcsMatched(base, words);
        const html = words.map((w, i) => (matched.has(i) ? esc(w) : `<mark>${esc(w)}</mark>`)).join(" ") || "—";
        const agree = k === 0 ? "réf." : (Math.max(base.length, words.length) ?
          (100 * matched.size / Math.max(base.length, words.length)).toFixed(0) + " %" : "—");
        const metrics = d.reference_provided ? `<td>${pct(r.wer)}</td><td>${r.chrf == null ? '—' : r.chrf.toFixed(1)}</td>` : "";
        body.insertAdjacentHTML("beforeend", `<tr><td class="fw-semibold">${esc(r.model_label)}</td>
          <td class="ar"><div class="ar-cell">${html}</div></td><td>${r.inference_time_s.toFixed(2)}</td>${metrics}<td>${agree}</td></tr>`);
      });
      tbl.classList.remove("d-none"); note.classList.remove("d-none");
    } catch (e) { AZ.showError(err, e.message); }
    finally { go.disabled = false; spin.classList.add("d-none"); }
  });
})();
