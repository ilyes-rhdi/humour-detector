/* DataScience Club — démo de classification d’expressions faciales.
 * L’inférence se fait dans le navigateur. Les classes prédites décrivent
 * des expressions visibles, pas l’état intérieur d’une personne.
 */

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const btnCamera = document.getElementById('btnCamera');
const btnStop = document.getElementById('btnStop');
const btnShot = document.getElementById('btnShot');
const btnDump = document.getElementById('btnDump');
const mirrorChk = document.getElementById('mirror');
const boxesChk = document.getElementById('showBoxes');
const lmChk = document.getElementById('showLM');
const blurChk = document.getElementById('blurFaces');
const trailsChk = document.getElementById('showTrails');
const sizeRange = document.getElementById('emojiSize');
const inpSizeRange = document.getElementById('inpSize');
const thrRange = document.getElementById('thr');
const smoothingRange = document.getElementById('smoothing');
const fileInput = document.getElementById('fileInput');
const statusEl = document.getElementById('status');
const stageState = document.getElementById('stageState');
const faceBadge = document.getElementById('faceBadge');
const placeholder = document.getElementById('placeholder');
const loading = document.getElementById('loading');
const loadingText = document.getElementById('loadingText');
const exprList = document.getElementById('exprList');
const labels = {
  dominantLabel: document.getElementById('dominantLabel'),
  dominantConfidence: document.getElementById('dominantConfidence'),
  dominantEmoji: document.getElementById('dominantEmoji'),
  qualityBadge: document.getElementById('qualityBadge'),
  qualityText: document.getElementById('qualityText'),
  facesMetric: document.getElementById('facesMetric'),
  inferenceMetric: document.getElementById('inferenceMetric'),
  fpsMetric: document.getElementById('fpsMetric'),
  scoreCaption: document.getElementById('scoreCaption')
};

const MODEL_BASE = './models';
const CLASSES = [
  { key: 'neutral', label: 'Neutre', emoji: '😐' },
  { key: 'happy', label: 'Joie', emoji: '😄' },
  { key: 'sad', label: 'Tristesse', emoji: '😢' },
  { key: 'angry', label: 'Colère', emoji: '😠' },
  { key: 'fearful', label: 'Peur', emoji: '😱' },
  { key: 'disgusted', label: 'Dégoût', emoji: '🤢' },
  { key: 'surprised', label: 'Surprise', emoji: '😮' }
];

let stream = null;
let running = false;
let cameraPending = false;
let modelsReady = false;
let lastDetections = null;
let currentSource = 'camera';
let currentImageFile = null;
let currentFrameReady = false;
let nextId = 1;
const tracks = new Map();
const trails = [];
const frameTimes = [];
const mosaicCanvas = document.createElement('canvas');
const mosaicContext = mosaicCanvas.getContext('2d');

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const setStatus = (message, state = 'PRÊT') => {
  statusEl.textContent = message;
  stageState.textContent = state;
};
const getOptions = () => new faceapi.TinyFaceDetectorOptions({
  inputSize: Number(inpSizeRange.value),
  scoreThreshold: Number(thrRange.value)
});
const getExpression = (key) => CLASSES.find((item) => item.key === key) || CLASSES[0];

function fitCanvasToSource(width, height) {
  // Les coordonnées du modèle restent alignées sur le bitmap affiché.
  canvas.width = width;
  canvas.height = height;
}

function drawFrame(source) {
  const width = canvas.width;
  const height = canvas.height;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (mirrorChk.checked) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(source, 0, 0, width, height);
  ctx.restore();
}

function centerOf(box) {
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

function emaExpressions(previous, current, previousWeight) {
  if (!previous) return { ...current };
  const result = {};
  for (const key of Object.keys(current)) {
    result[key] = previousWeight * (previous[key] || 0) + (1 - previousWeight) * current[key];
  }
  return result;
}

function assignTracks(detections) {
  const now = performance.now();
  const usedTrackIds = new Set();
  for (const detection of detections) {
    const center = centerOf(detection.detection.box);
    let bestId = null;
    let bestDistance = Infinity;
    for (const [id, track] of tracks.entries()) {
      if (usedTrackIds.has(id) || now - track.lastSeen > 1500) continue;
      const distance = Math.hypot(center.x - track.cx, center.y - track.cy);
      if (distance < bestDistance) {
        bestDistance = distance;
        bestId = id;
      }
    }
    const box = detection.detection.box;
    if (bestId !== null && bestDistance < Math.max(box.width, box.height)) {
      const track = tracks.get(bestId);
      track.cx = center.x;
      track.cy = center.y;
      track.lastSeen = now;
      track.exprEMA = emaExpressions(track.exprEMA, detection.expressions, Number(smoothingRange.value));
      detection.trackId = bestId;
      usedTrackIds.add(bestId);
    } else {
      const id = nextId++;
      tracks.set(id, { cx: center.x, cy: center.y, lastSeen: now, exprEMA: { ...detection.expressions } });
      detection.trackId = id;
      usedTrackIds.add(id);
    }
  }
  for (const [id, track] of tracks.entries()) {
    if (now - track.lastSeen > 3000) tracks.delete(id);
  }
}

function scoresFor(detection) {
  const track = detection.trackId && tracks.get(detection.trackId);
  return track ? track.exprEMA : detection.expressions;
}

function bestExpression(scores) {
  let best = CLASSES[0];
  let value = Number(scores?.[best.key]) || 0;
  for (const item of CLASSES.slice(1)) {
    const score = Number(scores?.[item.key]) || 0;
    if (score > value) {
      best = item;
      value = score;
    }
  }
  return { item: best, score: value };
}

function showEmptyResults(message) {
  labels.dominantLabel.textContent = 'Aucun visage';
  labels.dominantConfidence.textContent = message;
  labels.dominantEmoji.textContent = '◎';
  labels.qualityText.textContent = 'En attente';
  labels.qualityBadge.classList.remove('is-live', 'is-error');
  labels.scoreCaption.textContent = 'Aucun score à afficher';
  exprList.replaceChildren();
  const empty = document.createElement('p');
  empty.className = 'empty-state';
  empty.textContent = message;
  exprList.append(empty);
}

function renderResults(detections, sourceLabel) {
  labels.facesMetric.textContent = String(detections.length);
  faceBadge.textContent = detections.length + (detections.length > 1 ? ' visages' : ' visage');
  if (!detections.length) {
    showEmptyResults('Aucun visage détecté. Essaie avec plus de lumière et le visage face à la caméra.');
    labels.qualityText.textContent = 'Aucun visage';
    return;
  }

  const averageScores = {};
  for (const item of CLASSES) {
    averageScores[item.key] = detections.reduce((sum, detection) => {
      return sum + (Number(scoresFor(detection)[item.key]) || 0);
    }, 0) / detections.length;
  }
  const ranked = CLASSES.map((item) => ({ item, score: averageScores[item.key] })).sort((a, b) => b.score - a.score);
  const top = ranked[0];
  labels.dominantLabel.textContent = top.item.label;
  labels.dominantConfidence.textContent = Math.round(top.score * 100) + ' % du score moyen · ' +
    (detections.length === 1 ? '1 visage' : detections.length + ' visages');
  labels.dominantEmoji.textContent = top.item.emoji;
  labels.qualityText.textContent = 'Visage détecté';
  labels.qualityBadge.classList.add('is-live');
  labels.qualityBadge.classList.remove('is-error');
  labels.scoreCaption.textContent = sourceLabel + ' · moyenne sur ' + detections.length +
    (detections.length > 1 ? ' visages' : ' visage') + ' · scores non calibrés';

  exprList.replaceChildren();
  for (const entry of ranked) {
    const row = document.createElement('div');
    row.className = 'score-row' + (entry.item.key === top.item.key ? ' is-top' : '');
    const name = document.createElement('div');
    name.className = 'score-label';
    const emoji = document.createElement('span');
    emoji.textContent = entry.item.emoji;
    emoji.setAttribute('aria-hidden', 'true');
    const label = document.createElement('span');
    label.textContent = entry.item.label;
    name.append(emoji, label);

    const track = document.createElement('div');
    track.className = 'score-track';
    track.setAttribute('role', 'progressbar');
    track.setAttribute('aria-label', 'Score ' + entry.item.label);
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    track.setAttribute('aria-valuenow', String(Math.round(entry.score * 100)));
    const fill = document.createElement('div');
    fill.className = 'score-fill';
    fill.style.width = (clamp(entry.score, 0, 1) * 100) + '%';
    track.append(fill);
    const value = document.createElement('span');
    value.className = 'score-value';
    value.textContent = Math.round(entry.score * 100) + '%';
    row.append(name, track, value);
    exprList.append(row);
  }
}

function drawBoxesAndEmojis(detections) {
  const emojiSize = Number(sizeRange.value);
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  for (const detection of detections) {
    const box = detection.detection.box;
    const id = detection.trackId ?? '?';
    const result = bestExpression(scoresFor(detection));
    if (blurChk.checked) mosaicRegion(box, 9);
    if (boxesChk.checked) {
      ctx.strokeStyle = 'rgba(140, 232, 209, .94)';
      ctx.lineWidth = Math.max(2, canvas.width / 480);
      ctx.strokeRect(box.x, box.y, box.width, box.height);
      const text = 'ID ' + id + ' · ' + result.item.label + ' ' + Math.round(result.score * 100) + '%';
      ctx.font = Math.max(13, canvas.width / 75) + 'px system-ui, sans-serif';
      const textWidth = ctx.measureText(text).width;
      const labelY = Math.max(0, box.y - 34);
      ctx.fillStyle = 'rgba(7, 12, 16, .82)';
      ctx.fillRect(box.x, labelY, textWidth + 18, 27);
      ctx.fillStyle = '#eaf8f3';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, box.x + 9, labelY + 14);
    }
    if (lmChk.checked && detection.landmarks) {
      ctx.fillStyle = '#a4c9ff';
      for (const point of detection.landmarks.positions) {
        ctx.beginPath();
        ctx.arc(point.x, point.y, Math.max(2, canvas.width / 500), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    const size = Math.min(emojiSize * (canvas.width / 960), Math.max(38, box.width * 0.7));
    ctx.font = size + 'px Apple Color Emoji, Segoe UI Emoji, Noto Color Emoji, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(result.item.emoji, box.x + box.width / 2, Math.max(size, box.y - 7));
    if (trailsChk.checked) {
      const center = centerOf(box);
      trails.push({ x: center.x, y: center.y, life: 28 });
    }
  }
  ctx.restore();

  if (trailsChk.checked) {
    ctx.save();
    for (let index = trails.length - 1; index >= 0; index--) {
      const trail = trails[index];
      ctx.fillStyle = 'rgba(140, 232, 209, ' + (trail.life / 28 * 0.72) + ')';
      ctx.beginPath();
      ctx.arc(trail.x, trail.y, Math.max(3, canvas.width / 320), 0, Math.PI * 2);
      ctx.fill();
      trail.life -= 1;
      if (trail.life <= 0) trails.splice(index, 1);
    }
    ctx.restore();
  } else {
    trails.length = 0;
  }
}

function mosaicRegion(box, factor = 9) {
  const x = Math.max(0, Math.round(box.x));
  const y = Math.max(0, Math.round(box.y));
  const width = Math.min(canvas.width - x, Math.max(1, Math.round(box.width)));
  const height = Math.min(canvas.height - y, Math.max(1, Math.round(box.height)));
  if (!width || !height) return;
  mosaicCanvas.width = Math.max(1, Math.round(width / factor));
  mosaicCanvas.height = Math.max(1, Math.round(height / factor));
  mosaicContext.imageSmoothingEnabled = false;
  mosaicContext.clearRect(0, 0, mosaicCanvas.width, mosaicCanvas.height);
  mosaicContext.drawImage(canvas, x, y, width, height, 0, 0, mosaicCanvas.width, mosaicCanvas.height);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mosaicCanvas, 0, 0, mosaicCanvas.width, mosaicCanvas.height, x, y, width, height);
  ctx.restore();
}

function serializeDetections(detections) {
  const records = detections.map((detection) => {
    const box = detection.detection.box;
    const smoothedScores = scoresFor(detection);
    return {
      id: detection.trackId ?? null,
      box: {
        x: Number(box.x.toFixed(1)), y: Number(box.y.toFixed(1)),
        width: Number(box.width.toFixed(1)), height: Number(box.height.toFixed(1))
      },
      rawScores: { ...detection.expressions },
      smoothedScores: { ...smoothedScores },
      topExpression: bestExpression(smoothedScores).item.label
    };
  });
  return {
    timestamp: new Date().toISOString(),
    source: currentSource,
    model: 'face-api.js TinyFaceDetector + FaceExpressionNet',
    settings: {
      inputSize: Number(inpSizeRange.value),
      faceDetectionThreshold: Number(thrRange.value),
      previousFrameWeightEMA: Number(smoothingRange.value)
    },
    aggregation: 'Les scores affichés sont la moyenne des scores lissés par visage.',
    faceCount: records.length,
    detections: records
  };
}

function updateFPS() {
  frameTimes.push(performance.now());
  if (frameTimes.length > 20) frameTimes.shift();
  if (frameTimes.length > 1) {
    const elapsed = frameTimes[frameTimes.length - 1] - frameTimes[0];
    labels.fpsMetric.textContent = elapsed > 0
      ? String(Math.round((frameTimes.length - 1) * 1000 / elapsed))
      : '—';
  }
}

async function detectCurrentFrame(sourceLabel) {
  drawFrame(video);
  const start = performance.now();
  const options = getOptions();
  const detections = lmChk.checked
    ? await faceapi.detectAllFaces(canvas, options).withFaceLandmarks().withFaceExpressions()
    : await faceapi.detectAllFaces(canvas, options).withFaceExpressions();
  labels.inferenceMetric.textContent = String(Math.round(performance.now() - start));
  assignTracks(detections);
  drawBoxesAndEmojis(detections);
  renderResults(detections, sourceLabel);
  lastDetections = serializeDetections(detections);
  currentFrameReady = true;
  btnShot.disabled = false;
  btnDump.disabled = false;
  if (detections.length) {
    setStatus('Analyse en cours · ' + detections.length + (detections.length > 1 ? ' visages détectés.' : ' visage détecté.'), 'ANALYSE LIVE');
  } else {
    setStatus('Aucun visage détecté. Ajuste la lumière ou le cadrage.', 'AUCUN VISAGE');
  }
}

async function loop() {
  if (!running) return;
  try {
    await detectCurrentFrame('Caméra');
    updateFPS();
  } catch (error) {
    console.error(error);
    stopCamera();
    labels.qualityText.textContent = 'Erreur';
    labels.qualityBadge.classList.add('is-error');
    setStatus('L’analyse a échoué. Recharge la page puis réessaie.', 'ERREUR');
    return;
  }
  if (running) requestAnimationFrame(loop);
}

function cameraErrorMessage(error) {
  if (error?.name === 'NotAllowedError' || error?.name === 'PermissionDeniedError') {
    return 'Accès caméra refusé. Autorise la caméra dans les réglages du navigateur.';
  }
  if (error?.name === 'NotFoundError' || error?.name === 'DevicesNotFoundError') {
    return 'Aucune caméra disponible sur cet appareil.';
  }
  if (error?.name === 'NotReadableError' || error?.name === 'TrackStartError') {
    return 'La caméra est peut-être déjà utilisée par une autre application.';
  }
  return 'Impossible d’ouvrir la caméra. Vérifie les autorisations du navigateur.';
}

async function startCamera() {
  if (running || cameraPending || !modelsReady) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus('La caméra nécessite une page HTTPS ou localhost dans un navigateur récent.', 'CAMÉRA INDISPONIBLE');
    return;
  }
  cameraPending = true;
  btnCamera.disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    fitCanvasToSource(video.videoWidth || 960, video.videoHeight || 540);
    tracks.clear();
    trails.length = 0;
    nextId = 1;
    frameTimes.length = 0;
    currentSource = 'camera';
    currentFrameReady = false;
    placeholder.hidden = true;
    labels.facesMetric.textContent = '0';
    faceBadge.textContent = '0 visage';
    showEmptyResults('En attente de la première image de la caméra.');
    btnStop.disabled = false;
    btnShot.disabled = true;
    btnDump.disabled = true;
    labels.fpsMetric.textContent = '—';
    running = true;
    setStatus('Caméra active. Le traitement reste dans ton navigateur.', 'CAMÉRA ACTIVE');
    requestAnimationFrame(loop);
  } catch (error) {
    console.error(error);
    if (stream) stream.getTracks().forEach((track) => track.stop());
    stream = null;
    video.srcObject = null;
    setStatus(cameraErrorMessage(error), 'CAMÉRA INDISPONIBLE');
  } finally {
    cameraPending = false;
    if (!running) btnCamera.disabled = !modelsReady;
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  running = false;
  btnCamera.disabled = !modelsReady;
  btnStop.disabled = true;
  setStatus(currentFrameReady
    ? 'Caméra arrêtée. Le dernier résultat reste affiché.'
    : 'Caméra arrêtée.', 'ARRÊTÉ');
}

async function analyseImage(file) {
  stopCamera();
  tracks.clear();
  trails.length = 0;
  nextId = 1;
  currentSource = 'image';
  currentFrameReady = false;
  btnShot.disabled = true;
  btnDump.disabled = true;
  const objectUrl = URL.createObjectURL(file);
  const image = new Image();
  image.onload = async () => {
    try {
      const scale = Math.min(1, 1280 / image.width);
      fitCanvasToSource(Math.round(image.width * scale), Math.round(image.height * scale));
      drawFrame(image);
      placeholder.hidden = true;
      const start = performance.now();
      const options = getOptions();
      const detections = lmChk.checked
        ? await faceapi.detectAllFaces(canvas, options).withFaceLandmarks().withFaceExpressions()
        : await faceapi.detectAllFaces(canvas, options).withFaceExpressions();
      labels.inferenceMetric.textContent = String(Math.round(performance.now() - start));
      labels.fpsMetric.textContent = '—';
      assignTracks(detections);
      drawBoxesAndEmojis(detections);
      renderResults(detections, 'Image');
      lastDetections = serializeDetections(detections);
      currentFrameReady = true;
      btnShot.disabled = false;
      btnDump.disabled = false;
      setStatus('Image analysée · ' + detections.length + (detections.length > 1 ? ' visages détectés.' : ' visage détecté.'), 'IMAGE ANALYSÉE');
    } catch (error) {
      console.error(error);
      setStatus('L’image n’a pas pu être analysée. Vérifie son format et réessaie.', 'ERREUR');
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  };
  image.onerror = () => {
    URL.revokeObjectURL(objectUrl);
    placeholder.hidden = false;
    setStatus('Cette image n’a pas pu être ouverte.', 'IMAGE INVALIDE');
  };
  image.src = objectUrl;
}

async function reprocessCurrentImage() {
  if (currentImageFile && currentSource === 'image' && !running && modelsReady) {
    await analyseImage(currentImageFile);
  }
}

function downloadJSON() {
  if (!lastDetections) return;
  const blob = new Blob([JSON.stringify(lastDetections, null, 2)], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.download = 'datascience-club-expressions-' + Date.now() + '.json';
  anchor.href = url;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function updateControlValues() {
  document.getElementById('thrValue').textContent = Number(thrRange.value).toFixed(2).replace('.', ',');
  document.getElementById('inputSizeValue').textContent = inpSizeRange.value;
  document.getElementById('smoothingValue').textContent = Math.round(Number(smoothingRange.value) * 100) + ' %';
  document.getElementById('emojiSizeValue').textContent = sizeRange.value;
}

btnCamera.addEventListener('click', startCamera);
btnStop.addEventListener('click', stopCamera);
btnShot.addEventListener('click', () => {
  if (!currentFrameReady) return;
  const anchor = document.createElement('a');
  anchor.download = 'datascience-club-capture-' + Date.now() + '.png';
  anchor.href = canvas.toDataURL('image/png');
  anchor.click();
});
btnDump.addEventListener('click', downloadJSON);
fileInput.addEventListener('change', async (event) => {
  const file = event.target.files?.[0];
  if (!file || !modelsReady) return;
  currentImageFile = file;
  await analyseImage(file);
  fileInput.value = '';
});
[mirrorChk, boxesChk, lmChk, blurChk, trailsChk].forEach((input) => {
  input.addEventListener('change', reprocessCurrentImage);
});
[sizeRange, inpSizeRange, thrRange, smoothingRange].forEach((input) => {
  input.addEventListener('input', updateControlValues);
  input.addEventListener('change', reprocessCurrentImage);
});

updateControlValues();

(async function boot() {
  try {
    loading.hidden = false;
    if (!window.faceapi) throw new Error('La bibliothèque face-api.js est indisponible. Vérifie la connexion Internet puis recharge la page.');
    await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_BASE);
    await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_BASE);
    await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_BASE);
    modelsReady = true;
    btnCamera.disabled = false;
    loading.hidden = true;
    setStatus('Modèles prêts. Lance la caméra ou importe une image.', 'PRÊT');
    labels.qualityText.textContent = 'Prêt';
  } catch (error) {
    console.error(error);
    loadingText.textContent = 'Modèles indisponibles — vérifie Internet puis recharge.';
    loading.classList.add('loading-error');
    btnCamera.disabled = true;
    labels.qualityText.textContent = 'Erreur';
    labels.qualityBadge.classList.add('is-error');
    setStatus(error.message || 'Impossible de charger les modèles nécessaires.', 'ERREUR MODÈLE');
  }
})();
