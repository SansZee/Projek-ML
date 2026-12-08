import "./styles.css";

/* ════════════════════════════════════════════════════════════════
   Emotion Lens — perangkat, rekam + streaming chunk, auto-clip,
   linimasa sesi, deck klip (video + waveform WAV), prediksi multimodal.
   ════════════════════════════════════════════════════════════════ */

const DEFAULT_CLASSES = ["senang", "sedih", "marah", "takut", "netral", "terkejut"];
// Padanan roda emosi Plutchik — dasar pemilihan warna kelas di styles.css.
const CLASS_EN = { senang: "joy", sedih: "sadness", marah: "anger", takut: "fear", netral: "neutral", terkejut: "surprise" };
const MIME_PRIORITY = [
  "video/webm;codecs=vp9,opus",
  "video/webm;codecs=vp8,opus",
  "video/webm",
  "audio/webm;codecs=opus",
];
const CHUNK_MS = 1000;
const POLL_MS = 1800;
const TC_FPS = 30;
const MODS = [
  { key: "text", label: "Teks", short: "T" },
  { key: "audio", label: "Audio", short: "A" },
  { key: "visual", label: "Visual", short: "V" },
];
const MOD_KEYS = MODS.map((m) => m.key);

const ID_LIST = [
  "langSelect", "modelSelect", "stCam", "stCamVal", "stAsr", "stAsrVal", "stModel", "stModelVal",
  "notice", "noticeText", "noticeAction",
  "camInfo", "optGrid", "optMirror", "viewfinder", "preview", "tally", "tallyText", "tallyTime",
  "camOverlay", "camOverlayKicker", "camOverlayTitle", "camOverlayText", "camRetry",
  "transport", "recBtn", "recLabel", "reloadBtn", "uploadInput", "uploadBtn", "timecode", "meter", "meterFill", "meterPeak", "micDb",
  "tlState", "tlMeta", "tlRuler", "tlTrack", "tlClips", "tlDraft", "tlLive", "tlPlay",
  "deck", "clipVideo", "clipEmpty", "clipTag", "clipTime", "clipEmo", "clipDownload", "clipText",
  "clipFramesWrap", "clipFramesMeta", "clipFrames",
  "wave", "wavePlay", "waveCanvas", "waveTime", "clipAudio",
  "feedMeta", "optFollow", "sessionBar", "sessionSelect", "deleteSessionBtn", "feedScroll", "feedEmpty", "feedList", "draftCard", "draftText", "draftTime", "srStatus",
  "modText", "modAudio", "modVisual", "predictBody", "modHint", "predictRun",
];
const els = Object.fromEntries(ID_LIST.map((id) => [id, document.getElementById(id)]));
for (const [id, el] of Object.entries(els)) if (!el) console.error(`[emotion-lens] elemen #${id} tidak ditemukan`);

const state = {
  health: null,
  healthError: null,
  classes: DEFAULT_CLASSES,
  controlsInit: false,

  // perangkat
  stream: null,
  camStatus: "pending", // pending | ok | error
  camError: null,
  audioCtx: null,
  analyser: null,
  meterRaf: 0,
  meterPeak: 0,

  // sesi rekam
  recorder: null,
  mime: "",
  recording: false,
  finalizing: false,
  uploading: false,
  finalized: false,
  hasRun: false,
  startedAt: 0,
  recRaf: 0,
  lastSec: -1,
  pollTimer: 0,
  chunks: [],
  chunkQueue: Promise.resolve(),
  sessionReady: null,
  mediaId: null,
  sessionFailed: false,
  chunkFailed: false,
  chunksUploaded: 0,
  lastProcessedChunk: 0,
  processBusy: false,
  processPromise: null,
  fallback: false,
  duration: 0,
  elapsedFinal: 0,

  // hasil
  segments: [],
  partial: null,
  selectedId: null,
  selectToken: 0,
  follow: true,
  mirror: true,
  grid: false,

  // prediksi & riwayat
  enabled: { text: true, audio: true, visual: true },
  pred: { kind: "idle" },
  predToken: 0,
  preds: new Map(), // segId -> { label, conf }
  predCache: new Map(), // segId -> { parsed, enabled }
  sessions: [],
};

/* ───────── util ───────── */

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pad2 = (n) => String(Math.floor(n)).padStart(2, "0");

/** mm:ss.d — presisi 0,1 dtk untuk batas klip */
function fmt(sec) {
  const t = Math.max(0, Math.round((Number(sec) || 0) * 10));
  return `${pad2(Math.floor(t / 600))}:${((t % 600) / 10).toFixed(1).padStart(4, "0")}`;
}
function mmss(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  return `${pad2(s / 60)}:${pad2(s % 60)}`;
}
/** HH:MM:SS:FF */
function timecode(sec) {
  const v = Math.max(0, Number(sec) || 0);
  const whole = Math.floor(v);
  const f = Math.min(TC_FPS - 1, Math.floor((v - whole) * TC_FPS));
  return `${pad2(whole / 3600)}:${pad2((whole % 3600) / 60)}:${pad2(whole % 60)}:${pad2(f)}`;
}
const range = (a, b) => `${fmt(a)}–${fmt(b)}`;
const pct = (v, d = 0) => `${(Number(v) * 100).toFixed(d)}%`;
const frac = (v) => {
  const n = Number(v) || 0;
  return n > 1.5 ? n / 100 : n;
};
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const emoVar = (cls) => `var(--e-${String(cls).replace(/[^a-z_-]/gi, "")}, var(--e-netral))`;
const elapsedNow = () => (state.recording ? (performance.now() - state.startedAt) / 1000 : state.elapsedFinal);
const selectedSeg = () => state.segments.find((s) => s.id === state.selectedId) || null;
const clipCount = () => state.segments.filter((s) => s.clip).length;

class ApiError extends Error {
  constructor(message, status = 0, data = null) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

async function api(path, { method = "GET", json, form } = {}) {
  const init = { method };
  if (json !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(json);
  } else if (form) {
    init.body = form;
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Server tidak terjangkau. Pastikan backend berjalan di 127.0.0.1:8765.", 0);
  }
  const raw = await res.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : null;
  } catch {
    /* body bukan JSON */
  }
  if (!res.ok) {
    const d = data?.detail ?? data?.error ?? data?.reason ?? data?.message;
    const msg = typeof d === "string" ? d : d ? JSON.stringify(d) : `HTTP ${res.status}`;
    throw new ApiError(msg, res.status, data);
  }
  return data ?? {};
}

function pickMime() {
  if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return "";
  return MIME_PRIORITY.find((m) => MediaRecorder.isTypeSupported(m)) || "";
}

/* ───────── pemberitahuan ───────── */

let noticeHandler = null;
function setNotice(text, { tone = "warn", action = null, onAction = null } = {}) {
  els.notice.hidden = false;
  els.notice.dataset.tone = tone;
  els.noticeText.textContent = text;
  els.noticeAction.hidden = !action;
  els.noticeAction.textContent = action || "";
  noticeHandler = onAction;
}
function clearNotice() {
  els.notice.hidden = true;
  noticeHandler = null;
}
els.noticeAction.addEventListener("click", () => noticeHandler?.());

/* ───────── health ───────── */

async function loadHealth() {
  try {
    const h = await api("/api/health");
    if (!h || typeof h !== "object" || !h.asr || !h.model) {
      throw new ApiError("Respons /api/health tidak valid. Pastikan backend Emotion Lens (server.py) yang berjalan.");
    }
    state.health = h;
    state.healthError = null;
    state.classes = Array.isArray(h.classes) && h.classes.length ? h.classes : DEFAULT_CLASSES;
    fillControls(h);
    if (!state.recording && !state.finalizing) clearNotice();
  } catch (e) {
    state.health = null;
    state.healthError = e.message;
    if (!state.recording) {
      setNotice("Server offline — " + e.message, { action: "Hubungkan ulang", onAction: loadHealth });
    }
  }
  renderStatus();
  renderControls();
  renderPredict();
}

function fillControls(h) {
  const asr = h.asr || {};
  const models = asr.models?.length ? asr.models : [asr.model].filter(Boolean);
  const langs = asr.languages?.length ? asr.languages : [{ code: asr.language || "auto", label: asr.language || "auto" }];
  const prevModel = els.modelSelect.value;
  const prevLang = els.langSelect.value;
  els.modelSelect.innerHTML = models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
  els.langSelect.innerHTML = langs.map((l) => `<option value="${esc(l.code)}">${esc(l.label || l.code)}</option>`).join("");
  if (!state.controlsInit) {
    if (asr.model) els.modelSelect.value = asr.model;
    if (asr.language) els.langSelect.value = asr.language;
    state.controlsInit = true;
  } else {
    if (prevModel) els.modelSelect.value = prevModel;
    if (prevLang) els.langSelect.value = prevLang;
  }
}

/* ───────── perangkat ───────── */

function explainMediaError(err) {
  if (location.protocol === "file:") {
    return "Halaman dibuka lewat file://. Buka lewat http://127.0.0.1:8765 (server Python) atau http://127.0.0.1:5173 (dev).";
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return window.isSecureContext
      ? "Browser ini tidak mendukung akses kamera/mikrofon."
      : "Kamera hanya tersedia di konteks aman. Gunakan http://127.0.0.1 atau localhost, bukan alamat IP lain.";
  }
  switch (err?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Izin kamera/mikrofon ditolak. Izinkan lewat ikon gembok di address bar, lalu muat ulang perangkat.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "Kamera atau mikrofon tidak ditemukan. Sambungkan perangkat lalu muat ulang.";
    case "NotReadableError":
    case "AbortError":
      return "Perangkat sedang dipakai aplikasi lain. Tutup aplikasi tersebut lalu muat ulang.";
    default:
      return err?.message || "Gagal membuka kamera dan mikrofon.";
  }
}

function stopStream() {
  stopMeter();
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  els.preview.srcObject = null;
}

async function initDevices() {
  if (state.recording || state.finalizing) return;
  stopStream();
  state.camStatus = "pending";
  state.camError = null;
  renderDevice();
  if (location.protocol === "file:" || !navigator.mediaDevices?.getUserMedia) {
    state.camStatus = "error";
    state.camError = explainMediaError();
    return renderDevice();
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      // noiseSuppression sengaja mati: bisikan & ekspresi vokal harus utuh sampai Whisper.
      audio: { echoCancellation: true, autoGainControl: true, noiseSuppression: false },
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    });
    state.stream = stream;
    state.camStatus = "ok";
    els.preview.srcObject = stream;
    els.preview.play().catch(() => {});
    startMeter(stream);
  } catch (err) {
    state.camStatus = "error";
    state.camError = explainMediaError(err);
  }
  renderDevice();
}

function cameraInfoText() {
  const s = state.stream?.getVideoTracks()[0]?.getSettings?.();
  if (!s?.width) return "";
  return `${s.width}×${s.height}${s.frameRate ? ` · ${Math.round(s.frameRate)} fps` : ""}`;
}

/* ───────── level mikrofon (AnalyserNode terpisah; MediaRecorder tidak tersentuh) ───────── */

function startMeter(stream) {
  stopMeter();
  const tracks = stream.getAudioTracks();
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!tracks.length || !AC) return;
  try {
    state.audioCtx = new AC();
    const src = state.audioCtx.createMediaStreamSource(new MediaStream(tracks));
    const analyser = state.audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    src.connect(analyser); // tidak disambung ke destination: tanpa umpan balik
    state.analyser = analyser;
  } catch {
    state.audioCtx = null;
    state.analyser = null;
    return;
  }
  const buf = new Float32Array(state.analyser.fftSize);
  let level = 0;
  const loop = () => {
    if (!state.analyser) return;
    state.meterRaf = requestAnimationFrame(loop);
    state.analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    const db = Math.max(-60, 20 * Math.log10(Math.sqrt(sum / buf.length) || 1e-6));
    const target = (db + 60) / 60;
    level = target > level ? target : level * 0.88 + target * 0.12;
    state.meterPeak = Math.max(level, state.meterPeak - 0.005);
    els.meterFill.style.transform = `scaleX(${level.toFixed(3)})`;
    els.meterPeak.style.left = `calc(${(state.meterPeak * 100).toFixed(1)}% - 2px)`;
    els.meterPeak.style.opacity = state.meterPeak > 0.03 ? "0.9" : "0";
    els.micDb.textContent = db <= -59 ? "−∞" : String(Math.round(db));
    els.meter.setAttribute("aria-valuenow", String(Math.round(db)));
    if (!els.draftCard.hidden) els.draftCard.style.setProperty("--lvl", clamp01((level - 0.25) / 0.6).toFixed(3));
  };
  loop();
}

function stopMeter() {
  cancelAnimationFrame(state.meterRaf);
  state.meterRaf = 0;
  state.meterPeak = 0;
  state.analyser = null;
  if (state.audioCtx) {
    state.audioCtx.close().catch(() => {});
    state.audioCtx = null;
  }
  els.meterFill.style.transform = "scaleX(0)";
  els.meterPeak.style.opacity = "0";
  els.micDb.textContent = "−∞";
}

/* ───────── rekam & streaming ───────── */

function resetSession() {
  clearInterval(state.pollTimer);
  state.chunks = [];
  state.chunkQueue = Promise.resolve();
  state.sessionReady = null;
  state.mediaId = null;
  state.sessionFailed = false;
  state.chunkFailed = false;
  state.chunksUploaded = 0;
  state.lastProcessedChunk = 0;
  state.processBusy = false;
  state.processPromise = null;
  state.fallback = false;
  state.uploading = false;
  state.finalized = false;
  state.duration = 0;
  state.elapsedFinal = 0;
  state.segments = [];
  state.partial = null;
  state.selectedId = null;
  state.selectToken++;
  state.predToken++;
  state.pred = { kind: "idle" };
  state.preds.clear();
  state.predCache.clear();
  els.feedList.querySelectorAll("li.seg").forEach((li) => li.remove());
  clearDeck();
}

async function startRecording() {
  if (state.recording || state.finalizing) return;
  if (!state.stream) {
    await initDevices();
    if (!state.stream) return;
  }
  if (typeof MediaRecorder === "undefined") {
    setNotice("Browser ini tidak mendukung MediaRecorder. Gunakan Chrome, Edge, atau Firefox terbaru.");
    return;
  }
  state.audioCtx?.resume?.().catch(() => {});

  let recorder;
  const mime = pickMime();
  try {
    recorder = new MediaRecorder(state.stream, mime ? { mimeType: mime } : undefined);
  } catch (e) {
    setNotice("Gagal memulai perekam: " + (e.message || e.name));
    return;
  }

  resetSession();
  clearNotice();
  state.mime = recorder.mimeType || mime || "video/webm";
  state.recorder = recorder;
  state.recording = true;
  state.hasRun = true;

  const language = els.langSelect.value;
  const model = els.modelSelect.value;
  state.sessionReady = api("/api/session/start", { method: "POST", json: { language, model } }).then(
    (d) => {
      state.mediaId = d.media_id;
      renderFeedMeta();
      return d;
    },
    (err) => {
      state.sessionFailed = true;
      setNotice("Sesi live gagal dibuka (" + err.message + "). Rekaman tetap disimpan lokal dan dianalisis penuh setelah Stop.");
      return null;
    },
  );

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) {
      state.chunks.push(ev.data);
      enqueueChunk(ev.data);
    }
  };
  recorder.start(CHUNK_MS);

  state.startedAt = performance.now();
  state.lastSec = -1;
  state.pollTimer = setInterval(processTick, POLL_MS);
  state.recRaf = requestAnimationFrame(recLoop);
  renderAll();
}

// FIFO ketat: chunk 0 memuat header EBML WebM, urutan tidak boleh tertukar.
function enqueueChunk(blob) {
  state.chunkQueue = state.chunkQueue.then(async () => {
    const session = await state.sessionReady;
    if (!session || state.chunkFailed || !state.mediaId) return;
    const fd = new FormData();
    fd.append("chunk", blob, `chunk-${state.chunksUploaded}.webm`);
    try {
      await api(`/api/session/${state.mediaId}/chunk`, { method: "POST", form: fd });
      state.chunksUploaded++;
    } catch (err) {
      state.chunkFailed = true;
      setNotice("Upload chunk gagal (" + err.message + "). Beralih ke transkripsi file penuh setelah Stop.");
    }
  });
}

function processTick() {
  if (!state.recording || state.processBusy || !state.mediaId || state.sessionFailed || state.chunkFailed) return;
  if (state.chunksUploaded <= state.lastProcessedChunk) return;
  const target = state.chunksUploaded;
  state.processBusy = true;
  state.processPromise = api(`/api/session/${state.mediaId}/process`, { method: "POST", json: { final: false } })
    .then((data) => {
      if (!data.busy) state.lastProcessedChunk = target;
      if (state.recording) applyProcess(data);
    })
    .catch((err) => {
      console.warn("[emotion-lens] process:", err.message); // dicoba lagi pada tick berikutnya
    })
    .finally(() => {
      state.processBusy = false;
    });
}

function recLoop() {
  if (!state.recording) return;
  const t = elapsedNow();
  els.timecode.textContent = timecode(t);
  const sec = Math.floor(t);
  if (sec !== state.lastSec) {
    state.lastSec = sec;
    els.tallyTime.textContent = mmss(t);
    renderTimeline();
  } else {
    positionPlayheads();
  }
  state.recRaf = requestAnimationFrame(recLoop);
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  state.finalizing = true;
  clearInterval(state.pollTimer);
  cancelAnimationFrame(state.recRaf);
  state.elapsedFinal = (performance.now() - state.startedAt) / 1000;
  state.partial = null;
  renderAll();

  const recorder = state.recorder;
  const stopped = new Promise((resolve) => {
    recorder.onstop = resolve;
  });
  try {
    recorder.stop();
  } catch {
    /* sudah berhenti */
  }
  await stopped;
  await state.chunkQueue;
  if (state.processPromise) await state.processPromise.catch(() => {});

  let ok = false;
  if (state.chunksUploaded > 0 && !state.chunkFailed && !state.sessionFailed && state.mediaId) {
    try {
      let data = await api(`/api/session/${state.mediaId}/finalize`, { method: "POST", json: {} });
      for (let i = 0; i < 20 && data.busy && !data.finalized; i++) {
        await wait(700);
        data = await api(`/api/session/${state.mediaId}/finalize`, { method: "POST", json: {} });
      }
      applyProcess(data, { final: true });
      ok = true;
      await loadSessions();
    } catch (err) {
      setNotice("Finalisasi sesi gagal (" + err.message + "). Mencoba transkripsi file penuh…", { tone: "info" });
    }
  }
  if (!ok) await fallbackTranscribe();

  state.finalizing = false;
  state.finalized = true;
  if (!state.segments.length) announce("Rekaman selesai. Tidak ada ucapan terdeteksi.");
  else announce(`Rekaman selesai. ${state.segments.length} ucapan, ${clipCount()} klip.`);
  renderAll();
}

async function fallbackTranscribe() {
  if (!state.chunks.length) {
    setNotice("Tidak ada data rekaman yang tertangkap. Periksa kamera/mikrofon lalu coba lagi.");
    return;
  }
  state.fallback = true;
  setNotice("Streaming live tidak tersedia. Menganalisis rekaman penuh…", { tone: "info" });
  try {
    const blob = new Blob(state.chunks, { type: state.mime || "video/webm" });
    const fd = new FormData();
    fd.append("media", blob, "rekaman.webm");
    fd.append("language", els.langSelect.value);
    fd.append("model", els.modelSelect.value);
    fd.append("autoclip", "1");
    const data = await api("/api/transcribe", { method: "POST", form: fd });
    state.mediaId = data.media_id ?? state.mediaId;
    state.duration = data.duration ?? state.duration;
    const segs = data.committed_segments ?? data.segments ?? [];
    state.segments = segs.map((s, i) => ({ ...s, id: s.id ?? `s${i}` }));
    if (!state.segments.length) clearNotice();
    else {
      clearNotice();
      await loadSessions();
      const first = state.segments.find((s) => s.clip) || state.segments[0];
      if (first) selectSegment(first.id, { auto: false, predict: hasModel() });
    }
  } catch (err) {
    setNotice("Transkripsi gagal: " + err.message);
  }
}

function applyProcess(data, { final = false } = {}) {
  if (!data) return;
  if (data.media_id) state.mediaId = data.media_id;
  if (typeof data.duration === "number") state.duration = data.duration;
  if (Array.isArray(data.committed_segments)) {
    state.segments = data.committed_segments.map((s, i) => ({ ...s, id: s.id ?? `s${i}` }));
  }
  state.partial = final || !data.partial?.text ? null : data.partial;

  const fresh = (data.newly_clipped || []).filter(Boolean);
  if (fresh.length) {
    const last = fresh[fresh.length - 1];
    const seg = state.segments.find((s) => s.id === last.id) || last;
    announce(`Klip ${seg.id} siap: ${seg.text || ""}`);
    const idle = (els.clipVideo.paused || els.clipVideo.ended) && (els.clipAudio.paused || els.clipAudio.ended);
    if (state.follow && idle && seg.clip) selectSegment(seg.id, { auto: true, predict: final });
  }
  renderFeed();
  renderTimeline();
}

function announce(msg) {
  els.srStatus.textContent = msg;
}

/* ───────── pilih klip ───────── */

function normClip(c) {
  if (!c) return null;
  const clip = c.clip ?? c;
  if (!clip.video_url && !clip.audio_url) return null;
  return clip;
}

async function selectSegment(id, { auto = false, predict = !auto } = {}) {
  const seg = state.segments.find((s) => s.id === id);
  if (!seg) return;
  const token = ++state.selectToken;
  state.selectedId = id;
  const cached = state.predCache.get(id);
  const enabledMatch =
    cached && MOD_KEYS.every((k) => Boolean(cached.enabled?.[k]) === Boolean(state.enabled[k]));
  if (enabledMatch) {
    state.predToken++;
    state.pred = { kind: "ok", segId: id, parsed: cached.parsed, enabled: cached.enabled };
  } else if (state.pred.segId !== id) {
    state.predToken++;
    state.pred = { kind: "idle" };
  }
  renderSelection();

  if (!seg.clip) {
    showDeck(seg, null, { loading: true });
    if (state.recording || !state.mediaId) return; // auto-clip menyusul setelah jeda
    try {
      const data = await api("/api/clip", { method: "POST", json: { media_id: state.mediaId, start: seg.start, end: seg.end } });
      if (token !== state.selectToken) return;
      seg.clip = normClip(data);
      if (!seg.clip) throw new Error("Respons klip kosong.");
      renderFeed();
      renderTimeline();
    } catch (err) {
      if (token !== state.selectToken) return;
      showDeck(seg, null, { error: "Gagal memotong klip: " + err.message });
      return;
    }
  }
  showDeck(seg, seg.clip);
  if (!auto) {
    // Klik pengguna = gestur: putar klip langsung.
    const media = seg.clip.video_url ? els.clipVideo : seg.clip.audio_url ? els.clipAudio : null;
    media?.play().catch(() => {});
  }
  if (predict && hasModel() && !enabledMatch) runPredict(seg);
  else renderPredict();
}

function showDeck(seg, clip, { loading = false, error = "" } = {}) {
  const ready = !!clip;
  els.deck.dataset.state = !seg ? "empty" : ready ? "ready" : error ? "error" : "loading";
  els.deck.dataset.novideo = String(ready && !clip.video_url);

  if (!seg) {
    els.clipEmpty.innerHTML = `<strong>Belum ada klip dipilih</strong><span>Pilih ucapan di transkrip atau blok di linimasa.</span>`;
  } else if (error) {
    els.clipEmpty.innerHTML = `<strong>${esc(error)}</strong>`;
  } else if (!ready && loading) {
    els.clipEmpty.innerHTML = `<strong>Klip sedang dipotong</strong><span>Auto-crop berjalan setelah jeda bicara.</span>`;
  } else if (ready && !clip.video_url) {
    els.clipEmpty.innerHTML = `<strong>Video klip tidak tersedia</strong><span class="mono">${esc(seg.id)} · ${range(clip.start ?? seg.start, clip.end ?? seg.end)}</span>`;
  }

  const start = clip?.start ?? seg?.start;
  const end = clip?.end ?? seg?.end;
  els.clipTag.textContent = seg ? `klip ${seg.id}` : "klip —";
  els.clipTime.textContent = seg ? range(start, end) : "--:--.-–--:--.-";
  els.clipText.textContent = seg ? seg.text?.trim() || "(tanpa teks)" : "Klip hasil auto-crop tampil di sini lengkap dengan video, audio WAV, dan transkripnya.";
  renderDeckEmotion();

  if (ready) {
    setSrc(els.clipVideo, clip.video_url);
    setSrc(els.clipAudio, clip.audio_url);
  } else {
    els.clipVideo.pause();
    els.clipAudio.pause();
  }
  if (ready && clip.video_url) {
    els.clipDownload.href = clip.video_url;
    els.clipDownload.setAttribute("download", `emotion-lens_${seg.id}.mp4`);
    els.clipDownload.setAttribute("aria-disabled", "false");
  } else {
    els.clipDownload.removeAttribute("href");
    els.clipDownload.setAttribute("aria-disabled", "true");
  }
  els.wavePlay.disabled = !(ready && clip.audio_url);
  loadWave(ready ? clip : null);

  const frames = ready && Array.isArray(clip.frames) ? clip.frames : [];
  els.clipFramesWrap.hidden = !frames.length;
  if (frames.length) {
    els.clipFramesMeta.textContent = `Visual · ${frames.length}/16 frame wajah (224×224)`;
    els.clipFrames.innerHTML = frames
      .map(
        (url, idx) => `<a class="frame-thumb" href="${esc(url)}" target="_blank" rel="noopener" title="Frame ${idx + 1}/${frames.length} (224×224)"><img src="${esc(url)}" alt="Frame ${idx + 1}" loading="lazy" /><span>${idx + 1}</span></a>`,
      )
      .join("");
  } else {
    els.clipFrames.innerHTML = "";
  }
}

function renderDeckEmotion() {
  const seg = selectedSeg();
  const p = seg && state.preds.get(seg.id);
  els.clipEmo.hidden = !p;
  if (p) {
    els.clipEmo.style.setProperty("--c", emoVar(p.label));
    els.clipEmo.innerHTML = `<i></i>${esc(p.label)}${p.conf != null ? ` <b>${pct(p.conf)}</b>` : ""}`;
  }
}

function setSrc(media, url) {
  if (!url) {
    if (media.hasAttribute("src")) {
      media.pause();
      media.removeAttribute("src");
      media.load();
    }
    return;
  }
  const abs = new URL(url, location.href).href;
  if (media.src !== abs) {
    media.pause();
    media.src = url;
    media.load();
  }
}

function clearDeck() {
  showDeck(null, null);
  setSrc(els.clipVideo, "");
  setSrc(els.clipAudio, "");
}

/* ───────── waveform WAV ───────── */

const wave = { peaks: null, token: 0, raf: 0, colors: null };
const peakCache = new Map();

function waveColors() {
  if (!wave.colors) {
    const cs = getComputedStyle(document.documentElement);
    wave.colors = {
      played: cs.getPropertyValue("--accent").trim() || "#f08c2b",
      rest: "rgba(243, 241, 236, 0.3)",
      idle: "rgba(243, 241, 236, 0.1)",
    };
  }
  return wave.colors;
}

function computePeaks(audioBuffer, bins) {
  const data = audioBuffer.getChannelData(0);
  const size = Math.max(1, Math.floor(data.length / bins));
  const out = new Float32Array(bins);
  let max = 0;
  for (let b = 0; b < bins; b++) {
    let sum = 0;
    const start = b * size;
    const end = Math.min(data.length, start + size);
    for (let i = start; i < end; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / Math.max(1, end - start));
    out[b] = rms;
    if (rms > max) max = rms;
  }
  for (let b = 0; b < bins; b++) out[b] = max > 0 ? Math.pow(out[b] / max, 0.75) : 0;
  return out;
}

async function loadWave(clip) {
  const token = ++wave.token;
  wave.peaks = null;
  els.wave.dataset.state = clip ? "loading" : "empty";
  drawWave();
  updateWaveTime();
  if (!clip) return;
  try {
    let peaks = null;
    if (clip.peaks) {
      peaks = Float32Array.from(clip.peaks);
    } else if (clip.audio_url) {
      peaks = peakCache.get(clip.audio_url);
      if (!peaks) {
        const res = await fetch(clip.audio_url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
        const decoded = await new OAC(1, 2, 44100).decodeAudioData(buf);
        peaks = computePeaks(decoded, 600);
        peakCache.set(clip.audio_url, peaks);
      }
    }
    if (token !== wave.token) return;
    wave.peaks = peaks;
    els.wave.dataset.state = peaks ? "ready" : "flat";
  } catch {
    if (token !== wave.token) return;
    els.wave.dataset.state = "flat";
  }
  drawWave();
}

function audioProgress() {
  const a = els.clipAudio;
  return a.duration && Number.isFinite(a.duration) ? clamp01(a.currentTime / a.duration) : 0;
}

function drawWave() {
  const c = els.waveCanvas;
  const w = c.clientWidth;
  const h = c.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const { played, rest, idle } = waveColors();
  const progress = audioProgress();
  const BAR = 2;
  const GAP = 1;
  const n = Math.max(1, Math.floor((w + GAP) / (BAR + GAP)));
  const p = wave.peaks;
  for (let i = 0; i < n; i++) {
    let v = 0.05;
    if (p) {
      const s = Math.floor((i / n) * p.length);
      const e = Math.max(s + 1, Math.floor(((i + 1) / n) * p.length));
      v = 0;
      for (let j = s; j < e; j++) if (p[j] > v) v = p[j];
    }
    const bh = Math.max(2, v * (h - 2));
    ctx.fillStyle = !p ? idle : (i + 0.5) / n <= progress ? played : rest;
    ctx.fillRect(i * (BAR + GAP), Math.round((h - bh) / 2), BAR, bh);
  }
}

function updateWaveTime() {
  const a = els.clipAudio;
  const seg = selectedSeg();
  const clip = seg?.clip;
  const dur = a.duration && Number.isFinite(a.duration) ? a.duration : clip ? Math.max(0, (clip.end ?? seg.end) - (clip.start ?? seg.start)) : 0;
  els.waveTime.textContent = `${fmt(a.currentTime || 0)} / ${fmt(dur)}`;
  els.waveCanvas.setAttribute("aria-valuemax", dur.toFixed(1));
  els.waveCanvas.setAttribute("aria-valuenow", (a.currentTime || 0).toFixed(1));
  els.waveCanvas.setAttribute("aria-valuetext", `${fmt(a.currentTime || 0)} dari ${fmt(dur)}`);
}

function mediaPlaying() {
  const a = els.clipAudio;
  const v = els.clipVideo;
  return (!a.paused && !a.ended) || (!v.paused && !v.ended);
}

function mediaLoop() {
  drawWave();
  updateWaveTime();
  positionPlayheads();
  wave.raf = mediaPlaying() ? requestAnimationFrame(mediaLoop) : 0;
}
function kickMedia() {
  if (!wave.raf) wave.raf = requestAnimationFrame(mediaLoop);
}

function syncPlayButton() {
  const playing = !els.clipAudio.paused && !els.clipAudio.ended;
  els.wavePlay.dataset.playing = String(playing);
  els.wavePlay.setAttribute("aria-label", playing ? "Jeda audio klip" : "Putar audio klip");
}

function toggleAudio() {
  const a = els.clipAudio;
  if (!a.getAttribute("src")) return;
  if (a.paused || a.ended) a.play().catch(() => {});
  else a.pause();
}

function seekAudio(t) {
  const a = els.clipAudio;
  if (!a.duration || !Number.isFinite(a.duration)) return;
  a.currentTime = Math.min(a.duration, Math.max(0, t));
  kickMedia();
}

for (const ev of ["play", "pause", "ended", "seeked", "loadedmetadata", "emptied"]) {
  els.clipAudio.addEventListener(ev, () => {
    syncPlayButton();
    kickMedia();
  });
  els.clipVideo.addEventListener(ev, kickMedia);
}
// Satu sumber suara pada satu waktu.
els.clipAudio.addEventListener("play", () => {
  if (!els.clipVideo.paused) els.clipVideo.pause();
});
els.clipVideo.addEventListener("play", () => {
  if (!els.clipAudio.paused) els.clipAudio.pause();
});

els.wavePlay.addEventListener("click", toggleAudio);
els.waveCanvas.addEventListener("pointerdown", (e) => {
  const a = els.clipAudio;
  if (!a.duration || !Number.isFinite(a.duration)) return;
  const r = els.waveCanvas.getBoundingClientRect();
  seekAudio(((e.clientX - r.left) / r.width) * a.duration);
});
els.waveCanvas.addEventListener("keydown", (e) => {
  const a = els.clipAudio;
  const step = { ArrowLeft: -0.5, ArrowRight: 0.5 }[e.key];
  if (step) {
    e.preventDefault();
    seekAudio(a.currentTime + step);
  } else if (e.key === "Home") {
    e.preventDefault();
    seekAudio(0);
  } else if (e.key === "End") {
    e.preventDefault();
    seekAudio(a.duration);
  } else if (e.key === " " || e.key === "Enter") {
    e.preventDefault();
    toggleAudio();
  }
});
if ("ResizeObserver" in window) new ResizeObserver(() => drawWave()).observe(els.waveCanvas);

/* ───────── linimasa sesi ───────── */

const tl = { span: 0, clipsHtml: "" };

function timelineSpan() {
  if (!state.hasRun) return 30;
  const lastEnd = state.segments.reduce((m, s) => Math.max(m, Number(s.end) || 0), 0);
  const t = Math.max(state.duration || 0, elapsedNow() || 0, lastEnd, Number(state.partial?.end) || 0);
  if (state.recording) return Math.max(30, Math.ceil((t + 5) / 10) * 10);
  return Math.max(5, t);
}

function renderRuler(span) {
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200].find((s) => span / s <= 8) || 1800;
  const minor = step % 5 === 0 ? step / 5 : step / 2;
  let html = "";
  for (let k = 0; k * minor <= span + 1e-6; k++) {
    const t = k * minor;
    const major = Math.abs(t / step - Math.round(t / step)) < 1e-6;
    const left = (t / span) * 100;
    html += `<i class="tick${major ? " major" : ""}" style="left:${left.toFixed(3)}%">${major && left < 95 ? `<span>${mmss(t)}</span>` : ""}</i>`;
  }
  els.tlRuler.innerHTML = html;
  els.tlTrack.style.setProperty("--grid", `${((step / span) * 100).toFixed(4)}%`);
}

function renderTimeline() {
  const span = timelineSpan();
  if (span !== tl.span) {
    tl.span = span;
    renderRuler(span);
  }

  const html = state.segments
    .map((seg) => {
      const s = Number(seg.start) || 0;
      const e = Math.max(s, Number(seg.end) || s);
      const pred = state.preds.get(seg.id);
      const style = `left:${((s / span) * 100).toFixed(3)}%;width:${(((e - s) / span) * 100).toFixed(3)}%${pred ? `;--c:${emoVar(pred.label)}` : ""}`;
      const title = `${seg.id} · ${range(s, e)}${pred ? ` · ${pred.label}` : ""}`;
      return `<button type="button" tabindex="-1" class="tl-clip" data-id="${esc(seg.id)}" data-state="${seg.clip ? "ready" : "pending"}"${
        pred ? ` data-emo="${esc(pred.label)}"` : ""
      } aria-current="${seg.id === state.selectedId}" style="${style}" title="${esc(title)}" aria-label="${esc(title)}"><span>${esc(seg.id)}</span></button>`;
    })
    .join("");
  if (html !== tl.clipsHtml) {
    els.tlClips.innerHTML = html;
    tl.clipsHtml = html;
  }

  const p = state.recording && state.partial?.text ? state.partial : null;
  els.tlDraft.hidden = !p;
  if (p) {
    const s = Number(p.start) || 0;
    const e = Math.max(s, Number(p.end) || s);
    els.tlDraft.style.left = `${((s / span) * 100).toFixed(3)}%`;
    els.tlDraft.style.width = `${(((e - s) / span) * 100).toFixed(3)}%`;
  }

  let st = "idle";
  let label = "Siaga";
  if (state.recording) [st, label] = ["rec", "Merekam"];
  else if (state.finalizing) [st, label] = ["busy", "Finalisasi"];
  else if (state.finalized) [st, label] = ["done", state.fallback ? "Selesai · fallback" : "Selesai"];
  els.tlState.dataset.state = st;
  els.tlState.lastElementChild.textContent = label;
  els.tlMeta.textContent = state.hasRun
    ? `${state.segments.length} ucapan · ${clipCount()} klip · ${fmt(Math.max(state.duration || 0, elapsedNow() || 0))}`
    : "Rekam untuk mulai menandai ucapan";

  positionPlayheads();
}

function positionPlayheads() {
  const span = tl.span || timelineSpan();
  els.tlLive.hidden = !state.recording;
  if (state.recording) els.tlLive.style.left = `${Math.min(100, (elapsedNow() / span) * 100).toFixed(3)}%`;

  const seg = selectedSeg();
  const clip = seg?.clip;
  const v = els.clipVideo;
  const a = els.clipAudio;
  const media = !v.paused && !v.ended ? v : !a.paused && !a.ended ? a : null;
  els.tlPlay.hidden = !(media && clip);
  if (media && clip) {
    const t = (Number(clip.start ?? seg.start) || 0) + media.currentTime;
    els.tlPlay.style.left = `${Math.min(100, (t / span) * 100).toFixed(3)}%`;
  }
}

els.tlClips.addEventListener("click", (e) => {
  const b = e.target.closest(".tl-clip");
  if (b) selectSegment(b.dataset.id);
});

/* ───────── prediksi ───────── */

const hasModel = () => state.health?.model?.ready === true;
const anyModality = () => MOD_KEYS.some((k) => state.enabled[k]);

function toMap(p, keys = state.classes) {
  if (!p) return null;
  if (Array.isArray(p)) return Object.fromEntries(keys.map((c, i) => [c, Number(p[i]) || 0]));
  if (typeof p === "object") return Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Number(v) || 0]));
  return null;
}
const topOf = (map) => (map ? Object.entries(map).sort((a, b) => b[1] - a[1])[0] || null : null);

function parseResult(r = {}) {
  const probs = toMap(r.probs ?? r.probabilities ?? r.prob ?? r.scores);
  const top = topOf(probs);
  const label = String(r.label ?? r.emotion ?? r.prediction ?? r.pred ?? top?.[0] ?? "—");
  const confRaw = r.confidence ?? r.conf ?? probs?.[label] ?? top?.[1];
  const weights = r.weights ? toMap(r.weights, MOD_KEYS) : null;
  let perMod = null;
  if (r.per_modality_probs && typeof r.per_modality_probs === "object") {
    perMod = Object.fromEntries(Object.entries(r.per_modality_probs).map(([k, v]) => [k, toMap(v)]));
  }
  return { label, conf: confRaw == null ? null : clamp01(frac(confRaw)), probs, weights, perMod };
}

async function runPredict(seg) {
  seg = seg || selectedSeg();
  if (!seg || !hasModel()) return renderPredict();
  if (!anyModality()) return renderModHint();
  if (!state.mediaId) return;

  const token = ++state.predToken;
  const enabled = { ...state.enabled };
  state.pred = { kind: "loading", segId: seg.id };
  renderPredict();

  let data;
  try {
    data = await api("/api/predict", {
      method: "POST",
      json: {
        media_id: state.mediaId,
        seg_id: seg.id,
        start: seg.start,
        end: seg.end,
        text: seg.text,
        audio_url: seg.clip?.audio_url ?? null,
        frames: seg.clip?.frames ?? [],
        enabled,
      },
    });
  } catch (err) {
    data = err.data?.status ? err.data : { status: "error", error: err.message };
  }
  if (token !== state.predToken) return;

  if (data.status === "ok") {
    const parsed = parseResult(data.result ?? data);
    state.pred = { kind: "ok", segId: seg.id, parsed, enabled };
    state.preds.set(seg.id, { label: parsed.label, conf: parsed.conf });
    state.predCache.set(seg.id, { parsed, enabled });
    announce(`Prediksi klip ${seg.id}: ${parsed.label}${parsed.conf != null ? `, ${pct(parsed.conf)}` : ""}.`);
    renderFeed();
    renderTimeline();
    renderDeckEmotion();
  } else if (data.status === "unavailable") {
    state.pred = { kind: "unavailable", segId: seg.id, reason: data.reason || data.message || data.error || "Model belum tersedia." };
  } else {
    state.pred = { kind: "error", segId: seg.id, message: data.error || data.reason || data.message || data.detail || "Prediksi gagal." };
  }
  renderPredict();
}

function stripHTML(map) {
  if (!map) return "";
  return Object.entries(map)
    .map(([k, v]) => [k, clamp01(frac(v))])
    .filter(([, v]) => v > 0.004)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<i style="--c:${emoVar(k)};flex:${v.toFixed(4)} 1 0" title="${esc(k)} ${pct(v, 1)}"></i>`)
    .join("");
}

function readoutHTML(pred, seg) {
  const { label, conf, probs, weights, perMod } = pred.parsed;
  const rows = probs ? Object.entries(probs).map(([k, v]) => [k, clamp01(frac(v))]).sort((a, b) => b[1] - a[1]) : [];
  const confParts = conf == null ? ["—", ""] : [(conf * 100).toFixed(1), "%"];
  const modsUsed = MODS.filter((m) => pred.enabled[m.key]).map((m) => m.short).join("·");

  const dist = rows
    .map(
      ([k, v], i) => `<div class="dist-row" style="--c:${emoVar(k)}" data-top="${i === 0}">
        <i></i><span>${esc(k)}</span>
        <span class="bar"><i style="transform:scaleX(${v.toFixed(4)})"></i></span>
        <span class="num">${pct(v, 1)}</span>
      </div>`,
    )
    .join("");

  const modsBlock =
    weights || perMod
      ? `<div class="mods-ro">
          <span class="k-label">Kontribusi per modalitas</span>
          ${MODS.map((m) => {
            const on = !!pred.enabled[m.key];
            const w = weights?.[m.key];
            const pm = perMod?.[m.key];
            const t = topOf(pm);
            return `<div class="mrow" data-off="${!on}">
              <span class="mrow-k">${m.label}</span>
              <span class="mrow-w">${on && w != null ? pct(clamp01(frac(w))) : "—"}</span>
              <span class="strip">${on ? stripHTML(pm) : ""}</span>
              <span class="mrow-t"${t && on ? ` style="--c:${emoVar(t[0])}"` : ""}>${
                !on ? "nonaktif" : t ? `<i></i>${esc(t[0])} <b>${pct(clamp01(frac(t[1])))}</b>` : "—"
              }</span>
            </div>`;
          }).join("")}
        </div>`
      : "";

  return `<div class="readout" style="--c:${emoVar(label)}">
    <div class="ro-head">
      <div>
        <span class="k-label">Emosi dominan · ${esc(seg?.id ?? "")} · ${modsUsed}</span>
        <div class="ro-emo"><i></i>${esc(label)}</div>
      </div>
      <div class="ro-conf">
        <span class="k-label">Keyakinan</span>
        <b>${confParts[0]}<small>${confParts[1]}</small></b>
      </div>
    </div>
    ${rows.length ? `<div class="strip">${stripHTML(probs)}</div><div class="dist">${dist}</div>` : ""}
    ${modsBlock}
  </div>`;
}

function legendHTML() {
  return `<ul class="legend">${state.classes
    .map((c) => `<li style="--c:${emoVar(c)}"><i></i><span>${esc(c)}</span><small>${esc(CLASS_EN[c] || "")}</small></li>`)
    .join("")}</ul>`;
}

function renderPredict() {
  const p = state.pred;
  const seg = selectedSeg();
  let html;

  if (!state.health) {
    html = `<div class="pp" data-tone="warn">
      <p class="pp-kicker"><i class="led"></i>Backend tidak terjangkau</p>
      <h3>Prediksi menunggu server Emotion Lens</h3>
      <div class="reason">${esc(state.healthError || "Menghubungi /api/health…")}</div>
      <p class="pp-hint">Capture, auto-clip, dan prediksi berjalan lewat server lokal di 127.0.0.1:8765.</p>
    </div>`;
  } else if (!hasModel()) {
    const m = state.health.model || {};
    html = `<div class="pp">
      <p class="pp-kicker"><i class="led"></i>Pipeline Capture &amp; Auto-Clip Aktif</p>
      <h3>Checkpoint Fusi Belum Tersedia</h3>
      <div class="reason">${esc(m.reason || "Checkpoint fusi tidak ditemukan.")}${m.checkpoint ? `<span>checkpoint: ${esc(m.checkpoint)}</span>` : ""}</div>
      ${legendHTML()}
      <p class="pp-hint">Enam kelas target setelah checkpoint dimuat. Transkrip, klip, dan unduhan tetap berfungsi. Warna kelas mengikuti roda emosi Plutchik.</p>
    </div>`;
  } else if (p.kind === "loading") {
    html = `<div class="skeleton" aria-busy="true" aria-label="Memprediksi"><i></i><i></i><i></i><i></i><i></i></div>`;
  } else if (p.kind === "ok" && p.segId === seg?.id) {
    html = readoutHTML(p, seg);
  } else if (p.kind === "unavailable") {
    html = `<div class="pp" data-tone="idle">
      <p class="pp-kicker"><i class="led"></i>Model menolak permintaan</p>
      <h3>Prediksi belum tersedia untuk klip ini</h3>
      <div class="reason">${esc(p.reason)}</div>
    </div>`;
  } else if (p.kind === "error") {
    html = `<div class="pp" data-tone="warn">
      <p class="pp-kicker"><i class="led"></i>Galat server</p>
      <h3>Prediksi gagal</h3>
      <div class="reason">${esc(p.message)}</div>
      <p class="pp-hint">Periksa log server, lalu jalankan ulang lewat tombol di bawah.</p>
    </div>`;
  } else {
    html = `<div class="pp" data-tone="idle">
      <p class="pp-kicker"><i class="led"></i>Model fusi siap${state.health.model?.count > 1 ? ` · ensemble ×${state.health.model.count}` : ""}</p>
      <h3>${seg ? `Klip ${esc(seg.id)} dipilih. Jalankan prediksi untuk membaca emosinya.` : "Pilih klip untuk membaca emosinya."}</h3>
      ${legendHTML()}
      <p class="pp-hint">Matikan modalitas di kanan atas untuk uji ablasi. Warna kelas mengikuti roda emosi Plutchik.</p>
    </div>`;
  }
  els.predictBody.innerHTML = html;
  els.predictRun.disabled = !(seg && hasModel() && anyModality() && state.mediaId && p.kind !== "loading");
  els.predictRun.textContent = p.kind === "ok" && p.segId === seg?.id ? "Prediksi ulang" : "Prediksi klip";
  renderModHint();
}

function renderModHint() {
  const none = !anyModality();
  els.modHint.dataset.tone = none ? "warn" : "";
  els.modHint.textContent = none
    ? "Aktifkan minimal satu modalitas."
    : hasModel() && state.pred.kind === "ok"
      ? "Ubah modalitas untuk membandingkan kontribusinya."
      : "";
}

for (const [key, input] of [["text", els.modText], ["audio", els.modAudio], ["visual", els.modVisual]]) {
  input.addEventListener("change", () => {
    state.enabled[key] = input.checked;
    if (!anyModality()) {
      state.enabled[key] = true;
      input.checked = true;
      els.modHint.dataset.tone = "warn";
      els.modHint.textContent = "Minimal satu modalitas harus aktif.";
      return;
    }
    if (selectedSeg() && hasModel() && state.pred.kind !== "idle" && state.pred.kind !== "loading") runPredict();
    else renderPredict();
  });
}
els.predictRun.addEventListener("click", () => runPredict());

/* ───────── render: status, perangkat, kontrol ───────── */

function setStatus(el, valEl, tone, text, title) {
  el.dataset.tone = tone;
  valEl.textContent = text;
  el.title = title || "";
}

function renderStatus() {
  if (state.recording) setStatus(els.stCam, els.stCamVal, "rec", "REC", "Merekam kamera dan mikrofon");
  else if (state.camStatus === "ok") setStatus(els.stCam, els.stCamVal, "ok", "Aktif", cameraInfoText());
  else if (state.camStatus === "error") setStatus(els.stCam, els.stCamVal, "warn", "Tanpa sinyal", state.camError);
  else setStatus(els.stCam, els.stCamVal, "busy", "Izin…", "Menunggu izin kamera dan mikrofon");

  const h = state.health;
  if (!h) {
    setStatus(els.stAsr, els.stAsrVal, state.healthError ? "warn" : "idle", state.healthError ? "Offline" : "—", state.healthError);
    setStatus(els.stModel, els.stModelVal, "idle", "—");
    return;
  }
  const a = h.asr || {};
  const dev = String(a.device || "?").toUpperCase();
  if (a.error) setStatus(els.stAsr, els.stAsrVal, "warn", `${dev} · galat`, a.error);
  else if (a.ready) setStatus(els.stAsr, els.stAsrVal, "ok", dev, `Whisper ${a.model} siap di ${dev}`);
  else setStatus(els.stAsr, els.stAsrVal, "idle", dev, `Whisper ${a.model} dimuat saat sesi pertama`);

  if (hasModel()) {
    const n = h.model.count;
    setStatus(els.stModel, els.stModelVal, "ok", n > 1 ? `Siap ×${n}` : "Siap", h.model.checkpoint);
  } else {
    setStatus(els.stModel, els.stModelVal, "idle", "Belum ada", h.model?.reason);
  }
}

function renderControls() {
  const locked = state.recording || state.finalizing || state.uploading;
  const ready = !!state.health;
  els.langSelect.disabled = locked || !ready;
  els.modelSelect.disabled = locked || !ready;
  els.reloadBtn.disabled = locked;
  els.uploadBtn.disabled = locked || !ready;
  els.sessionSelect.disabled = locked || !ready || state.sessions.length === 0;
  els.deleteSessionBtn.disabled = locked || !ready || !state.mediaId;
  els.recBtn.disabled = state.finalizing || state.uploading || (state.camStatus !== "ok" && !state.recording);
  els.recBtn.dataset.state = state.recording ? "recording" : state.finalizing ? "busy" : "idle";
  els.recLabel.textContent = state.recording ? "Stop & Finalisasi" : state.finalizing ? "Memfinalisasi…" : "Mulai Rekam";
  els.transport.dataset.rec = String(state.recording);
}

function renderDevice() {
  const ok = state.camStatus === "ok";
  els.camOverlay.hidden = ok;
  if (!ok) {
    const err = state.camStatus === "error";
    els.camOverlay.dataset.tone = err ? "error" : "";
    els.camOverlayKicker.textContent = err ? "TANPA SINYAL" : "MENUNGGU IZIN";
    els.camOverlayTitle.textContent = err ? "Kamera belum terhubung" : "Menyiapkan kamera";
    els.camOverlayText.textContent = err ? state.camError : "Izinkan akses kamera dan mikrofon saat diminta browser.";
    els.camRetry.hidden = !err;
  }
  els.camInfo.textContent = cameraInfoText() || (ok ? "live" : "tanpa input");
  renderStatus();
  renderControls();
  renderTally();
}

function renderTally() {
  const t = els.tally;
  els.tallyTime.hidden = !(state.recording || state.finalizing);
  let s = "nosignal";
  let label = "TANPA SINYAL";
  if (state.recording) [s, label] = ["rec", "REC"];
  else if (state.finalizing) [s, label] = ["busy", "MEMPROSES"];
  else if (state.stream) [s, label] = ["preview", "PRATINJAU"];
  t.dataset.state = s;
  els.tallyText.textContent = label;
  els.viewfinder.dataset.tally = state.recording ? "rec" : "off";
  els.viewfinder.classList.toggle("mirrored", state.mirror);
  els.viewfinder.dataset.grid = String(state.grid);
}

function renderTimecode() {
  const t = elapsedNow();
  els.timecode.textContent = timecode(t);
  els.tallyTime.textContent = mmss(t);
}

/* ───────── render: feed transkrip ───────── */

const DL_ICON = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v7.5m0 0L5 7m3 3 3-3M3 13h10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

function buildSeg() {
  const li = document.createElement("li");
  li.className = "seg";
  li.innerHTML = `
    <button type="button" class="seg-main">
      <span class="seg-tc mono"><b></b><i></i></span>
      <span class="seg-body">
        <span class="seg-text"></span>
        <span class="seg-meta mono"><span class="seg-id"></span><span class="seg-conf"></span><span class="emo" hidden></span></span>
      </span>
    </button>
    <div class="seg-side">
      <span class="badge"></span>
      <a class="dl" download hidden title="Unduh klip MP4">${DL_ICON}MP4</a>
    </div>`;
  return li;
}

function updateSeg(li, seg) {
  const q = (s) => li.querySelector(s);
  const text = (seg.text || "").trim();
  const pred = state.preds.get(seg.id);
  const selected = seg.id === state.selectedId;
  li.dataset.id = seg.id;
  li.dataset.selected = String(selected);
  if (pred) li.style.setProperty("--c", emoVar(pred.label));
  else li.style.removeProperty("--c");

  q(".seg-tc b").textContent = fmt(seg.start);
  q(".seg-tc i").textContent = fmt(seg.end);
  const t = q(".seg-text");
  t.textContent = text || "(tanpa teks)";
  t.dataset.empty = String(!text);
  q(".seg-id").textContent = seg.id;
  const fc = Array.isArray(seg.clip?.frames) ? seg.clip.frames.length : 0;
  const modsText = seg.clip
    ? fc > 0 ? `${fc}f · WAV` : "WAV"
    : typeof seg.avg_prob === "number" ? `ASR ${pct(seg.avg_prob)}` : "";
  q(".seg-conf").textContent = modsText;
  const emo = q(".emo");
  emo.hidden = !pred;
  if (pred) {
    emo.style.setProperty("--c", emoVar(pred.label));
    emo.innerHTML = `<i></i>${esc(pred.label)}${pred.conf != null ? ` <b>${pct(pred.conf)}</b>` : ""}`;
  }

  const badge = q(".badge");
  const dl = q(".dl");
  if (seg.clip) {
    badge.textContent = "KLIP SIAP";
    badge.dataset.tone = "ready";
    dl.hidden = !seg.clip.video_url;
    if (seg.clip.video_url) {
      dl.href = seg.clip.video_url;
      dl.setAttribute("download", `emotion-lens_${seg.id}.mp4`);
    }
  } else {
    badge.textContent = state.recording ? "MEMOTONG" : "SEGMEN";
    badge.dataset.tone = state.recording ? "busy" : "";
    dl.hidden = true;
  }
  const main = q(".seg-main");
  main.setAttribute("aria-pressed", String(selected));
  main.setAttribute(
    "aria-label",
    `${seg.id}, ${range(seg.start, seg.end)}. ${text || "tanpa teks"}.${seg.clip ? " Klip siap." : ""}${pred ? ` Prediksi ${pred.label}.` : ""}`,
  );
}

function renderFeedMeta() {
  els.feedMeta.textContent = state.mediaId ? `sesi ${state.mediaId}` : state.recording ? "membuka sesi…" : "belum ada sesi";
}

function renderFeed() {
  const list = els.feedList;
  const scroller = els.feedScroll;
  const nearBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
  const existing = new Map([...list.querySelectorAll("li.seg")].map((li) => [li.dataset.id, li]));

  state.segments.forEach((seg, i) => {
    const key = String(seg.id);
    const li = existing.get(key) || buildSeg();
    updateSeg(li, seg);
    const ref = list.children[i] || els.draftCard;
    if (ref !== li) list.insertBefore(li, ref);
    existing.delete(key);
  });
  existing.forEach((li) => li.remove());

  const showDraft = state.recording && !!state.partial?.text;
  els.draftCard.hidden = !showDraft;
  if (showDraft) {
    els.draftText.textContent = state.partial.text.trim();
    els.draftTime.textContent = fmt(state.partial.start);
  }

  renderFeedMeta();
  const empty = els.feedEmpty;
  empty.hidden = state.segments.length > 0 || showDraft;
  if (!empty.hidden) {
    if (state.recording) {
      empty.innerHTML = `<h3>Mendengarkan…</h3><p>Ucapan dipotong otomatis setiap ada jeda bicara dan muncul di sini sebagai klip.</p>`;
    } else if (state.uploading) {
      empty.innerHTML = `<h3>Memproses berkas</h3><p>Menjalankan transkripsi, memotong klip audio/video, dan mengekstrak 16 frame wajah…</p>`;
    } else if (state.finalizing) {
      empty.innerHTML = `<h3>Memfinalisasi</h3><p>Mengirim chunk terakhir dan menunggu transkrip akhir dari server.</p>`;
    } else if (state.finalized) {
      empty.innerHTML = `<h3>Tidak ada ucapan terdeteksi</h3><p>Bicara lebih dekat ke mikrofon, pastikan meter MIC bergerak, dan cek bahasa transkrip.</p>`;
    } else {
      empty.innerHTML = `<h3>Belum ada ucapan</h3>
        <p>Mulai rekam. Setiap jeda bicara memotong klip baru berisi video, audio, dan transkripnya.</p>
        <dl class="keys">
          <dt><kbd>R</kbd></dt><dd>Mulai rekam / stop</dd>
          <dt><kbd>↑</kbd><kbd>↓</kbd></dt><dd>Pindah antar ucapan</dd>
          <dt><kbd>Enter</kbd></dt><dd>Putar klip dan prediksi emosinya</dd>
        </dl>`;
    }
  }
  if (state.recording && nearBottom) scroller.scrollTop = scroller.scrollHeight;
}

function renderSelection() {
  els.feedList.querySelectorAll("li.seg").forEach((li) => {
    const on = li.dataset.id === String(state.selectedId);
    li.dataset.selected = String(on);
    li.querySelector(".seg-main").setAttribute("aria-pressed", String(on));
  });
  els.tlClips.querySelectorAll(".tl-clip").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === String(state.selectedId))));
  tl.clipsHtml = "";
  renderPredict();
}

els.feedList.addEventListener("click", (ev) => {
  const main = ev.target.closest(".seg-main");
  if (main) selectSegment(main.closest("li.seg").dataset.id);
});
els.feedList.addEventListener("keydown", (ev) => {
  if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(ev.key)) return;
  const btns = [...els.feedList.querySelectorAll(".seg-main")];
  const i = btns.indexOf(document.activeElement);
  if (i < 0) return;
  ev.preventDefault();
  const next =
    ev.key === "Home" ? 0 : ev.key === "End" ? btns.length - 1 : Math.min(btns.length - 1, Math.max(0, i + (ev.key === "ArrowDown" ? 1 : -1)));
  btns[next].focus();
  btns[next].scrollIntoView({ block: "nearest" });
});

function renderAll() {
  renderStatus();
  renderControls();
  renderTally();
  renderTimecode();
  renderTimeline();
  renderFeed();
  renderPredict();
}

/* ───────── wiring ───────── */

async function loadSessions({ autoOpen = false } = {}) {
  try {
    const res = await api("/api/sessions");
    state.sessions = Array.isArray(res.sessions) ? res.sessions : [];
  } catch {
    state.sessions = [];
  }
  renderSessions();
  renderControls();
  if (autoOpen && !state.hasRun && !state.recording && state.sessions.length > 0) {
    await openSavedSession(state.sessions[0].media_id);
  }
}

function renderSessions() {
  const list = state.sessions;
  els.sessionBar.hidden = list.length === 0;
  if (!list.length) {
    els.sessionSelect.innerHTML = "";
    return;
  }
  const hasActive = list.some((s) => s.media_id === state.mediaId);
  const opts = [];
  if (!hasActive) {
    opts.push(`<option value="" selected>${state.mediaId ? `Sesi aktif (${esc(state.mediaId)})` : "Pilih video tersimpan…"}</option>`);
  }
  for (const it of list) {
    const kind = it.source === "live" ? "Live" : "Video";
    const label = `${kind} · ${it.title} · ${it.segment_count} klip · ${fmt(it.duration)}`;
    const sel = it.media_id === state.mediaId ? " selected" : "";
    opts.push(`<option value="${esc(it.media_id)}"${sel}>${esc(label)}</option>`);
  }
  els.sessionSelect.innerHTML = opts.join("");
}

async function openSavedSession(mediaId) {
  if (!mediaId || state.recording || state.finalizing || state.uploading) return;
  try {
    const s = await api(`/api/sessions/${encodeURIComponent(mediaId)}`);
    resetSession();
    state.hasRun = true;
    state.mediaId = s.media_id ?? mediaId;
    state.duration = s.duration ?? 0;
    state.elapsedFinal = state.duration;
    state.finalized = true;
    const segs = Array.isArray(s.segments) ? s.segments : [];
    state.segments = segs.map((seg, i) => ({ ...seg, id: seg.id ?? `s${i}` }));
    const savedPreds = s.preds && typeof s.preds === "object" ? s.preds : {};
    for (const [segId, raw] of Object.entries(savedPreds)) {
      if (!raw || raw.status !== "ok") continue;
      const parsed = parseResult(raw);
      const en = raw.enabled && typeof raw.enabled === "object" ? raw.enabled : { text: true, audio: true, visual: true };
      state.preds.set(segId, { label: parsed.label, conf: parsed.conf });
      state.predCache.set(segId, { parsed, enabled: en });
    }
    clearNotice();
    renderSessions();
    renderAll();
    const first = state.segments.find((seg) => seg.clip) || state.segments[0];
    if (first) {
      await selectSegment(first.id, { auto: true, predict: !state.predCache.has(first.id) && hasModel() });
    }
  } catch (err) {
    setNotice("Gagal membuka riwayat video: " + err.message);
  }
}

async function deleteCurrentSession() {
  const id = state.mediaId;
  if (!id || state.recording || state.finalizing || state.uploading) return;
  try {
    await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
    state.sessions = state.sessions.filter((s) => s.media_id !== id);
    resetSession();
    if (state.sessions.length > 0) {
      await openSavedSession(state.sessions[0].media_id);
    } else {
      state.hasRun = false;
      renderSessions();
      renderAll();
    }
  } catch (err) {
    setNotice("Gagal menghapus sesi: " + err.message);
  }
}

async function uploadMediaFile(file) {
  if (!file || state.recording || state.finalizing || state.uploading) return;
  resetSession();
  state.hasRun = true;
  state.uploading = true;
  state.finalizing = true;
  renderAll();
  setNotice(`Memproses "${file.name}" (transkrip + potong klip + 16 frame wajah)…`, { tone: "info" });

  try {
    const fd = new FormData();
    fd.append("media", file, file.name || "upload.mp4");
    fd.append("language", els.langSelect.value);
    fd.append("model", els.modelSelect.value);
    fd.append("autoclip", "1");
    const data = await api("/api/transcribe", { method: "POST", form: fd });
    state.mediaId = data.media_id ?? null;
    state.duration = data.duration ?? 0;
    state.elapsedFinal = state.duration;
    const segs = data.committed_segments ?? data.segments ?? [];
    state.segments = segs.map((s, i) => ({ ...s, id: s.id ?? `s${i}` }));
    state.finalizing = false;
    state.uploading = false;
    state.finalized = true;
    clearNotice();
    await loadSessions();
    renderAll();
    const first = state.segments.find((s) => s.clip) || state.segments[0];
    if (first) {
      announce(`Video selesai diproses: ${state.segments.length} klip.`);
      await selectSegment(first.id, { auto: false, predict: hasModel() });
    } else {
      announce("Video selesai diproses, tetapi tidak ada ucapan terdeteksi.");
    }
  } catch (err) {
    state.finalizing = false;
    state.uploading = false;
    state.finalized = true;
    setNotice("Unggah video gagal: " + err.message);
    renderAll();
  }
}

els.recBtn.addEventListener("click", () => (state.recording ? stopRecording() : startRecording()));
els.reloadBtn.addEventListener("click", () => {
  initDevices();
  loadHealth();
});
els.uploadBtn.addEventListener("click", () => {
  if (!els.uploadBtn.disabled) els.uploadInput.click();
});
els.uploadInput.addEventListener("change", () => {
  const file = els.uploadInput.files?.[0];
  els.uploadInput.value = "";
  if (file) uploadMediaFile(file);
});
els.sessionSelect.addEventListener("change", () => {
  const id = els.sessionSelect.value;
  if (id && id !== state.mediaId) openSavedSession(id);
});
els.deleteSessionBtn.addEventListener("click", deleteCurrentSession);
els.camRetry.addEventListener("click", initDevices);

function bindToggle(btn, key, after) {
  btn.addEventListener("click", () => {
    state[key] = !state[key];
    btn.setAttribute("aria-pressed", String(state[key]));
    after?.();
  });
}
bindToggle(els.optFollow, "follow");
bindToggle(els.optMirror, "mirror", renderTally);
bindToggle(els.optGrid, "grid", renderTally);

// Pintasan global: R = rekam / stop (di luar kontrol interaktif).
document.addEventListener("keydown", (ev) => {
  if (ev.key.toLowerCase() !== "r" || ev.metaKey || ev.ctrlKey || ev.altKey || ev.repeat) return;
  const tag = (ev.target.tagName || "").toLowerCase();
  if (["input", "select", "textarea", "button", "a", "video", "audio", "canvas"].includes(tag)) return;
  if (els.recBtn.disabled) return;
  ev.preventDefault();
  els.recBtn.click();
});

function shutdown() {
  try {
    if (state.recorder && state.recorder.state !== "inactive") state.recorder.stop();
  } catch {
    /* abaikan */
  }
  stopStream();
}
window.addEventListener("beforeunload", shutdown);
window.addEventListener("pagehide", shutdown);

/* ───────── boot ───────── */


async function boot() {
  clearDeck();
  renderDevice();
  renderAll();
  requestAnimationFrame(() => requestAnimationFrame(() => document.documentElement.classList.remove("is-booting")));
  initDevices();
  await loadHealth();
  await loadSessions({ autoOpen: true });
}

boot();
