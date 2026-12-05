const $ = (id) => document.getElementById(id);

const state = {
  health: null,
  stream: null,
  recorder: null,
  chunks: [],
  mediaId: null,
  segments: [],
  selectedId: null,
  timerId: null,
  startedAt: 0,
};

const EMOJI_FALLBACK = ["senang", "sedih", "marah", "takut", "netral", "terkejut"];

/* ── util ─────────────────────────────────────────────────────────────── */
function fmtClock(ms) {
  const total = Math.floor(ms / 1000);
  return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}
function fmtTime(seconds) {
  const s = Math.max(0, seconds);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}
function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}
async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok && !data.status) throw new Error(data.error || data.reason || `HTTP ${res.status}`);
  return data;
}

/* ── status helpers ───────────────────────────────────────────────────── */
function setChip(el, text, tone = "muted") {
  el.textContent = text;
  el.dataset.tone = tone;
}
function setPipeline(index, status) {
  const li = document.querySelector(`.pipeline li:nth-child(${index + 1})`);
  if (!li) return;
  li.dataset.state = status;
  const chip = li.querySelector(".chip");
  const labels = {
    ready: "SIAP",
    active: "PROSES",
    done: "SELESAI",
    idle: "BERIKUTNYA",
  };
  chip.textContent = labels[status] || "BERIKUTNYA";
}
function setStage(index) {
  document.querySelectorAll(".step").forEach((el, i) => {
    el.classList.toggle("is-current", i === index);
    el.classList.toggle("is-done", i < index);
  });
}
function note(text, tone = "warn") {
  const box = $("prediction-note");
  if (!text) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.className = `note ${tone === "danger" ? "note-danger" : "note-warn"}`;
  box.textContent = text;
}

/* ── health / init ────────────────────────────────────────────────────── */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    state.health = await res.json();
  } catch {
    setChip($("ready-chip"), "SERVER OFFLINE", "danger");
    return;
  }
  const classes = state.health.classes?.length ? state.health.classes : EMOJI_FALLBACK;
  $("class-grid").innerHTML = classes.map((c) => `<span>${c}</span>`).join("");

  if (state.health.model.ready) {
    setChip($("model-chip"), "MODEL SIAP", "good");
  } else {
    setChip($("model-chip"), "MODEL BELUM ADA", "muted");
    note(`${state.health.model.reason}. UI tetap bisa merekam, transkrip, dan memotong klip.`, "warn");
  }
  setChip($("ready-chip"), state.health.model.ready ? "SIAP MEREKAM" : "SIAP (TANPA MODEL)", state.health.model.ready ? "good" : "muted");
}

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    setChip($("camera-chip"), "AKSES DITOLAK", "danger");
    setChip($("session-chip"), "TANPA KAMERA", "muted");
    $("device-line").textContent = "Kamera belum diizinkan";
    $("camera-hint").hidden = false;
    $("camera-hint").textContent = `Kamera/mikrofon tidak bisa diakses: ${err.message}. Pastikan halaman dibuka lewat http://127.0.0.1 (bukan file://) dan izin browser diberikan.`;
    $("cam-status").classList.add("is-off");
    $("mic-status").classList.add("is-off");
    return;
  }
  const preview = $("preview");
  preview.srcObject = state.stream;
  $("viewport").classList.add("is-live");

  const hasVideo = state.stream.getVideoTracks().length > 0;
  const hasAudio = state.stream.getAudioTracks().length > 0;
  $("cam-status").classList.add(hasVideo ? "is-on" : "is-off");
  $("cam-status").lastChild.textContent = hasVideo ? "Kamera siap" : "Kamera tidak ada";
  $("mic-status").classList.add(hasAudio ? "is-on" : "is-off");
  $("mic-status").lastChild.textContent = hasAudio ? "Mikrofon siap" : "Mikrofon tidak ada";

  setChip($("camera-chip"), "KAMERA SIAP", "good");
  setChip($("preview-chip"), "PRATINJAU AKTIF", "good");
  setChip($("session-chip"), "SESI SIAP", "good");
  const track = state.stream.getVideoTracks()[0];
  const label = track?.label || "Kamera";
  $("device-line").textContent = `${label} · Mikrofon ${hasAudio ? "aktif" : "tidak ada"}`;
  $("record-btn").disabled = !hasAudio;
  if (!hasAudio) $("device-line").textContent = `${label} · mikrofon tidak tersedia — transkripsi butuh audio`;
}

/* ── recording ────────────────────────────────────────────────────────── */
function pickMime() {
  const candidates = [
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
    "audio/webm;codecs=opus",
  ];
  return candidates.find((type) => window.MediaRecorder && MediaRecorder.isTypeSupported(type)) || "";
}

function startRecording() {
  if (!state.stream) return;
  note("");
  state.chunks = [];
  const mimeType = pickMime();
  state.recorder = new MediaRecorder(state.stream, mimeType ? { mimeType } : undefined);
  state.recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size > 0) state.chunks.push(event.data);
  });
  state.recorder.addEventListener("stop", onRecordingStopped);
  state.recorder.start(500);

  state.startedAt = Date.now();
  state.timerId = setInterval(() => {
    $("rec-time").textContent = fmtClock(Date.now() - state.startedAt);
  }, 200);
  $("rec-time").textContent = "00:00";

  $("record-btn").hidden = true;
  $("stop-btn").hidden = false;
  $("device-btn").disabled = true;
  document.body.classList.add("is-recording");
  setChip($("preview-chip"), "MEREKAM", "danger");
  setPipeline(0, "active");
  setStage(0);
}

async function stopRecording() {
  if (!state.recorder || state.recorder.state === "inactive") return;
  state.recorder.stop();
  clearInterval(state.timerId);
  $("stop-btn").hidden = true;
  $("record-btn").hidden = false;
  $("device-btn").disabled = false;
  document.body.classList.remove("is-recording");
  setChip($("preview-chip"), "PRATINJAU AKTIF", "good");
}

async function onRecordingStopped() {
  const type = state.recorder.mimeType || "video/webm";
  const blob = new Blob(state.chunks, { type });
  const elapsed = Date.now() - state.startedAt;
  setPipeline(0, "done");
  setPipeline(1, "active");
  setStage(1);
  setChip($("transcript-chip"), "MENTRANSKRIP…", "accent");
  setChip($("session-chip"), "MEMPROSES", "accent");

  const form = new FormData();
  form.append("media", blob, "rekaman.webm");
  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.mediaId = data.media_id;
    state.segments = data.segments || [];
    renderSegments();
    setPipeline(1, "done");
    setChip($("transcript-chip"), `${state.segments.length} POTONGAN`, state.segments.length ? "good" : "muted");
    setChip($("session-chip"), "SESI SIAP", "good");
    if (!state.segments.length) {
      note("Tidak ada ucapan terdeteksi pada rekaman ini. Coba bicara lebih dekat ke mikrofon.", "warn");
    } else {
      note("");
      setPipeline(2, "ready");
    }
  } catch (err) {
    setChip($("transcript-chip"), "GAGAL", "danger");
    setChip($("session-chip"), "SESI SIAP", "good");
    setPipeline(1, "idle");
    note(`Transkripsi gagal: ${err.message}`, "danger");
  }
  $("rec-time").textContent = fmtClock(elapsed);
}

/* ── transcript ───────────────────────────────────────────────────────── */
function renderSegments() {
  const list = $("segments");
  $("transcript-empty").hidden = state.segments.length > 0;
  list.hidden = state.segments.length === 0;
  list.innerHTML = "";
  state.segments.forEach((seg) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "segment";
    btn.dataset.id = seg.id;
    btn.innerHTML = `<span class="time">${fmtTime(seg.start)}–${fmtTime(seg.end)}</span><span class="text"></span>`;
    btn.querySelector(".text").textContent = seg.text;
    btn.addEventListener("click", () => selectSegment(seg));
    li.appendChild(btn);
    list.appendChild(li);
  });
}

async function selectSegment(seg) {
  state.selectedId = seg.id;
  document.querySelectorAll(".segment").forEach((el) => {
    el.classList.toggle("is-selected", el.dataset.id === seg.id);
  });
  setStage(2);
  setChip($("prediction").querySelector(".chip"), "MENGANALISIS…", "accent");
  note("");

  const payload = { media_id: state.mediaId, start: seg.start, end: seg.end };
  try {
    const clip = await api("/api/clip", payload);
    $("clip-preview").hidden = false;
    $("clip-video").src = clip.video_url;
    $("clip-audio").src = clip.audio_url;
    setPipeline(2, "done");
  } catch (err) {
    note(`Gagal memotong klip: ${err.message}`, "danger");
  }

  try {
    const result = await api("/api/predict", { ...payload, text: seg.text, enabled: { text: true, audio: true, visual: true } });
    if (result.status === "unavailable") {
      setChip($("prediction").querySelector(".chip"), "MODEL BELUM ADA", "muted");
      note(`${result.reason}. Klip dan transkrip sudah siap untuk analisis setelah model tersedia.`, "warn");
      return;
    }
    renderPrediction(result);
    setPipeline(3, "done");
    setChip($("prediction").querySelector(".chip"), "HASIL SIAP", "good");
  } catch (err) {
    setChip($("prediction").querySelector(".chip"), "GAGAL", "danger");
    note(`Prediksi gagal: ${err.message}`, "danger");
  }
}

function renderPrediction(result) {
  const classes = result.classes || EMOJI_FALLBACK;
  $("prediction-empty").hidden = true;
  $("prediction-result").hidden = false;
  $("predicted-label").textContent = result.prediction;
  $("predicted-conf").textContent = pct(result.confidence);

  const top = result.probs.indexOf(Math.max(...result.probs));
  $("bars").innerHTML = classes
    .map((name, i) => `
      <li class="${i === top ? "is-top" : ""}">
        <span>${name}</span>
        <span class="track"><span class="fill" style="width:${(result.probs[i] * 100).toFixed(1)}%"></span></span>
        <span class="value">${pct(result.probs[i])}</span>
      </li>`)
    .join("");

  if (result.weights) {
    $("weights").hidden = false;
    const labels = { text: "teks", audio: "audio", visual: "visual" };
    $("weights").innerHTML = `<p>KONTRIBUSI MODALITAS</p><ul>${
      Object.entries(result.weights)
        .map(([mod, w]) => `<li>${labels[mod] || mod} ${Math.round(w * 100)}%</li>`)
        .join("")
    }</ul>`;
  }
}

/* ── wiring ───────────────────────────────────────────────────────────── */
$("record-btn").addEventListener("click", startRecording);
$("stop-btn").addEventListener("click", stopRecording);
$("device-btn").addEventListener("click", async () => {
  state.stream?.getTracks().forEach((track) => track.stop());
  $("viewport").classList.remove("is-live");
  await startCamera();
});

window.addEventListener("beforeunload", () => {
  state.stream?.getTracks().forEach((track) => track.stop());
});

loadHealth().then(startCamera);
