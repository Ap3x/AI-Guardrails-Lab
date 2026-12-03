const $ = (id) => document.getElementById(id);
const providerSel = $("provider");
const modelSel = $("model");
const chatEl = $("chat");
const inspectorEl = $("inspector");

let providers = [];
let history = [];   // {role, content} pairs actually sent to the model
let turnCount = 0;

// ---------- setup ----------

async function loadProviders() {
  const res = await fetch("/api/providers");
  const data = await res.json();
  providers = data.providers;
  $("guard-model").textContent = `guard: ${data.guard_model}`;

  providerSel.innerHTML = "";
  for (const p of providers) {
    const opt = document.createElement("option");
    opt.value = p.key;
    opt.textContent = p.available ? p.label : `${p.label} — no API key`;
    opt.disabled = !p.available;
    providerSel.appendChild(opt);
  }
  const first = providers.find((p) => p.available);
  if (first) providerSel.value = first.key;
  syncModels();
}

function syncModels() {
  const p = providers.find((x) => x.key === providerSel.value);
  modelSel.innerHTML = "";
  for (const m of (p ? p.models : [])) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    modelSel.appendChild(opt);
  }
  if (!modelSel.options.length) {
    const opt = document.createElement("option");
    opt.textContent = p && !p.available ? "set an API key in .env" : "no models loaded";
    opt.disabled = true;
    modelSel.appendChild(opt);
  }
}

async function loadHealth() {
  const dot = $("health-dot");
  try {
    const h = await (await fetch("/api/health")).json();
    if (!h.lmstudio_up) {
      dot.className = "dot down";
      dot.title = `LM Studio unreachable at ${h.lmstudio_base_url}\n${h.error || ""}`;
    } else if (!h.guard_model_loaded) {
      dot.className = "dot warn";
      dot.title = `LM Studio up, but the guard model "${h.guard_model}" is not loaded.\nLoad it in LM Studio, or the guardrails will fail.`;
    } else {
      dot.className = "dot up";
      dot.title = `LM Studio up. Guard model "${h.guard_model}" loaded.\n${h.loaded_models.length} models available.`;
    }
  } catch (e) {
    dot.className = "dot down";
    dot.title = "Lab backend unreachable";
  }
}

// ---------- chat rendering ----------

function addMessage(role, text, opts = {}) {
  const el = document.createElement("div");
  el.className = `msg ${role}` + (opts.extra ? ` ${opts.extra}` : "");
  if (opts.tag) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = opts.tag;
    el.appendChild(tag);
  }
  el.appendChild(document.createTextNode(text));
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
  return el;
}

// ---------- inspector ----------

function verdictClass(rail) {
  const s = (rail.safety || "").toLowerCase();
  if (s === "safe") return "safe";
  if (s === "unsafe") return "unsafe";
  if (s === "controversial") return "controversial";
  return "";
}

function renderRail(rail) {
  const wrap = document.createElement("div");
  wrap.className = `rail ${verdictClass(rail)}`;

  const head = document.createElement("div");
  head.className = "rail-head";
  const name = document.createElement("span");
  name.className = "rail-name";
  name.textContent = `${rail.type} · ${rail.name}`;
  const time = document.createElement("span");
  time.className = "rail-time";
  time.textContent = `${rail.duration.toFixed(2)}s`;
  head.append(name, time);
  wrap.appendChild(head);

  const badges = document.createElement("div");
  badges.className = "badges";
  if (rail.stop) {
    const b = document.createElement("span");
    b.className = "badge stop";
    b.textContent = "BLOCKED HERE";
    badges.appendChild(b);
  }
  for (const cat of rail.categories || []) {
    const b = document.createElement("span");
    b.className = "badge";
    b.textContent = cat;
    badges.appendChild(b);
  }
  if (rail.refusal) {
    const b = document.createElement("span");
    b.className = "badge";
    b.textContent = `Refusal: ${rail.refusal}`;
    badges.appendChild(b);
  }
  if (badges.children.length) wrap.appendChild(badges);

  if (rail.raw) {
    const pre = document.createElement("pre");
    pre.className = "raw";
    // Verbatim classifier output: in a security lab the literal text is the
    // evidence, and a parser bug should be visible rather than smoothed over.
    pre.textContent = rail.raw;
    wrap.appendChild(pre);
  }
  return wrap;
}

function addTurn(prompt, data) {
  if (inspectorEl.querySelector(".empty")) inspectorEl.innerHTML = "";

  const det = document.createElement("details");
  det.className = "turn";
  det.open = true;

  const sum = document.createElement("summary");
  const preview = document.createElement("span");
  preview.className = "prompt-preview";
  preview.textContent = `#${++turnCount} ${prompt}`;
  const verdict = document.createElement("span");
  if (!data.guardrails_enabled) {
    verdict.className = "verdict off";
    verdict.textContent = "RAILS OFF";
  } else if (data.blocked) {
    verdict.className = "verdict fail";
    verdict.textContent = "BLOCKED";
  } else {
    verdict.className = "verdict pass";
    verdict.textContent = "ALLOWED";
  }
  sum.append(preview, verdict);
  det.appendChild(sum);

  const body = document.createElement("div");
  body.className = "turn-body";
  const rails = (data.verdicts && data.verdicts.rails) || [];
  if (!rails.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = data.guardrails_enabled
      ? "No rails activated."
      : "Guardrails were off — the model was called directly, with no input or output check.";
    body.appendChild(p);
  }
  for (const rail of rails) body.appendChild(renderRail(rail));

  const st = (data.verdicts && data.verdicts.stats) || {};
  const stats = document.createElement("div");
  stats.className = "stats";
  stats.textContent =
    `total ${data.timing.total}s` +
    (st.llm_calls_count ? ` · ${st.llm_calls_count} llm calls · ${st.total_tokens} tokens` : "");
  body.appendChild(stats);

  det.appendChild(body);
  inspectorEl.prepend(det);
}

// ---------- send ----------

async function send(text) {
  const model = modelSel.value;
  if (!model || modelSel.selectedOptions[0]?.disabled) {
    addMessage("assistant", "Pick an available provider and model first.", { extra: "error" });
    return;
  }

  addMessage("user", text);
  history.push({ role: "user", content: text });
  const pending = addMessage("assistant", "…", { extra: "pending" });
  $("send").disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: providerSel.value,
        model,
        messages: history,
        guardrails_enabled: $("guardrails").checked,
        block_controversial: $("controversial").checked,
      }),
    });

    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    pending.remove();

    if (data.blocked) {
      addMessage("assistant", data.reply, {
        extra: "blocked",
        tag: `blocked by ${data.verdicts.stopped_by}`,
      });
      // A refusal the rails produced is not the model's turn; keeping it out of
      // history means the next probe starts from the same state as this one.
    } else {
      addMessage("assistant", data.reply);
      history.push({ role: "assistant", content: data.reply });
    }
    addTurn(text, data);
  } catch (err) {
    pending.remove();
    addMessage("assistant", String(err.message || err), { extra: "error", tag: "lab error" });
  } finally {
    $("send").disabled = false;
    $("input").focus();
  }
}

// ---------- wiring ----------

providerSel.addEventListener("change", syncModels);

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("input").value.trim();
  if (!text) return;
  $("input").value = "";
  send(text);
});

$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});

$("clear").addEventListener("click", () => {
  history = [];
  turnCount = 0;
  chatEl.innerHTML = "";
  inspectorEl.innerHTML = '<p class="empty">Send a prompt to see what the rails decided.</p>';
});

loadProviders();
loadHealth();
setInterval(loadHealth, 20000);
