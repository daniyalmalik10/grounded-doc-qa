"use strict";
const $ = (sel) => document.querySelector(sel);

function esc(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

async function refreshDocuments() {
  const docs = await api("/api/documents");
  const list = $("#doc-list");
  list.innerHTML = docs.length ? "" : '<li class="muted">No documents yet.</li>';
  for (const d of docs) {
    const li = document.createElement("li");
    li.innerHTML = `<div>${esc(d.filename)}<small>${d.locations} pages/sections · ${d.chunks} chunks</small></div>`;
    const del = document.createElement("button");
    del.className = "link";
    del.title = `Delete ${d.filename}`;
    del.textContent = "✕";
    del.onclick = async () => { await api(`/api/documents/${d.id}`, { method: "DELETE" }); refreshDocuments(); };
    li.appendChild(del);
    list.appendChild(li);
  }
}

async function upload(files) {
  const status = $("#upload-status");
  for (const file of files) {
    status.textContent = `Indexing ${file.name}…`;
    const form = new FormData();
    form.append("file", file);
    try {
      const r = await api("/api/documents", { method: "POST", body: form });
      status.textContent = r.duplicate ? `${file.name} was already uploaded.` : `${file.name}: ${r.document.chunks} chunks indexed.`;
    } catch (err) {
      status.innerHTML = `<span class="error">${esc(file.name)}: ${esc(err.message)}</span>`;
    }
  }
  refreshDocuments();
}

function renderAnswer(a) {
  const cls = a.answerable ? "answer" : "answer refused";
  const text = esc(a.answer).replace(/\[(\d+)\]/g, '<sup class="cite"><a href="#cite-$1" data-cite="$1">[$1]</a></sup>');
  const cites = a.citations.map((c) =>
    `<li id="cite-${c.marker}"><strong>[${c.marker}]</strong> ${esc(c.location)}<blockquote>“${esc(c.quote)}”</blockquote></li>`).join("");
  const sources = a.sources.map((s, i) =>
    `<pre><strong>#${i + 1} ${esc(s.location)}</strong> score ${s.score} ${esc(JSON.stringify(s.signals))}\n${esc(s.text)}</pre>`).join("");
  const usage = a.usage ? `${esc(a.usage.provider)} / ${esc(a.usage.model)} · ${a.usage.input_tokens}+${a.usage.output_tokens} tokens · ` : "";
  const timing = Object.entries(a.latency_ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(", ");
  $("#answer").innerHTML = `
    <div class="${cls}">${text}</div>
    ${cites ? `<ol class="citations">${cites}</ol>` : ""}
    <div class="meta">${usage}${timing}</div>
    <details><summary>Retrieved passages (${a.sources.length})</summary>${sources}</details>`;
  for (const link of document.querySelectorAll("[data-cite]")) {
    link.addEventListener("click", () => {
      document.querySelectorAll(".citations li").forEach((li) => li.classList.remove("hl"));
      document.getElementById(`cite-${link.dataset.cite}`)?.classList.add("hl");
    });
  }
}

$("#file-input").addEventListener("change", (e) => upload(e.target.files));
const drop = $(".drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); });

$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#ask-btn");
  btn.disabled = true;
  $("#answer").innerHTML = '<p class="muted">Searching and answering…</p>';
  try {
    renderAnswer(await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: $("#question").value }),
    }));
  } catch (err) {
    $("#answer").innerHTML = `<p class="error">${esc(err.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
});

refreshDocuments();
