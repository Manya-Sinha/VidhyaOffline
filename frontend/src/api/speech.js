import { requestJson } from './http';

const TARGET_SAMPLE_RATE = 16000;
const EDGE_SILENCE_SAMPLES = Math.round(0.18 * TARGET_SAMPLE_RATE);

export async function getSpeechCapabilities() {
  return requestJson('/api/speech/capabilities');
}

export async function transcribeAudio(wavBlob, language = 'English') {
  const form = new FormData();
  form.append('file', wavBlob, 'recording.wav');
  form.append('language', language);
  return requestJson('/api/speech/transcribe', {
    method: 'POST',
    body: form,
  });
}

export async function synthesizeSpeech(text, language = 'English') {
  let response;
  try {
    response = await fetch('/api/speech/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, language }),
    });
  } catch (error) {
    throw new Error(`Could not reach the local backend: ${error.message}`);
  }

  if (!response.ok) {
    let detail = `Text-to-speech failed (${response.status})`;
    try {
      const data = await response.json();
      if (typeof data.detail === 'string') detail = data.detail;
    } catch {
      // Ignore JSON parse error
    }
    throw new Error(detail);
  }
  return response.blob();
}

export async function requestMicStream() {
  const preferredConstraints = {
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      sampleRate: { ideal: TARGET_SAMPLE_RATE },
    },
  };
  try {
    return await navigator.mediaDevices.getUserMedia(preferredConstraints);
  } catch (err) {
    if (err?.name === 'OverconstrainedError' || err?.name === 'TypeError') {
      return navigator.mediaDevices.getUserMedia({ audio: true });
    }
    throw err;
  }
}

export function pickRecorderMimeType() {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return '';
  }
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/mp4',
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || '';
}

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i += 1) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

function encodeMonoWav(samples, sampleRate = TARGET_SAMPLE_RATE) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true); // PCM
  view.setUint16(20, 1, true); // Linear PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

function preprocessSamples(rawSamples) {
  const length = rawSamples.length;
  if (!length) {
    return {
      samples: new Float32Array(0),
      stats: { durationSec: 0, peak: 0, rms: 0, clipped: false, tooQuiet: true },
    };
  }

  let sum = 0;
  let rawPeak = 0;
  let clippedSamples = 0;
  for (let i = 0; i < length; i += 1) {
    const val = rawSamples[i];
    sum += val;
    const abs = Math.abs(val);
    if (abs > rawPeak) rawPeak = abs;
    if (abs >= 0.99) clippedSamples += 1;
  }
  const dcOffset = sum / length;

  let peak = 0;
  let sqSum = 0;
  const centered = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const s = rawSamples[i] - dcOffset;
    centered[i] = s;
    const abs = Math.abs(s);
    if (abs > peak) peak = abs;
    sqSum += s * s;
  }
  const rms = Math.sqrt(sqSum / length);
  const clipped = clippedSamples / length > 0.001 || clippedSamples >= 32;
  const tooQuiet = peak < 0.012 || rms < 0.0015;

  let gain = 1;
  if (peak > 1e-4 && peak < 0.5) {
    gain = Math.min(4, 0.707 / peak);
  } else if (peak > 0.98) {
    gain = 0.95 / peak;
  }

  const padded = new Float32Array(length + EDGE_SILENCE_SAMPLES * 2);
  for (let i = 0; i < length; i += 1) {
    const scaled = centered[i] * gain;
    padded[EDGE_SILENCE_SAMPLES + i] = Math.max(-1, Math.min(1, scaled));
  }

  return {
    samples: padded,
    stats: {
      durationSec: Number((length / TARGET_SAMPLE_RATE).toFixed(2)),
      peak: Number(rawPeak.toFixed(4)),
      rms: Number(rms.toFixed(4)),
      clipped,
      tooQuiet,
    },
  };
}

export async function prepareAudioForTranscription(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('This browser does not support offline audio decoding.');
  }
  const arrayBuffer = await blob.arrayBuffer();
  const audioCtx = new AudioCtx();
  try {
    const decoded = await audioCtx.decodeAudioData(arrayBuffer);
    const frameCount = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));
    const offlineCtx = new OfflineAudioContext(1, frameCount, TARGET_SAMPLE_RATE);
    const source = offlineCtx.createBufferSource();
    source.buffer = decoded;
    source.connect(offlineCtx.destination);
    source.start(0);
    const rendered = await offlineCtx.startRendering();
    const { samples, stats } = preprocessSamples(rendered.getChannelData(0));
    return {
      wavBlob: encodeMonoWav(samples, TARGET_SAMPLE_RATE),
      audioStats: stats,
    };
  } finally {
    audioCtx.close().catch(() => {});
  }
}

export async function convertAudioBlobToWav(blob) {
  const { wavBlob } = await prepareAudioForTranscription(blob);
  return wavBlob;
}

export function describeMicError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Microphone permission was denied. Please allow microphone access in your browser settings and try again.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No microphone was found on this device.';
  }
  if (name === 'NotReadableError') {
    return 'Your microphone is currently in use by another application.';
  }
  return err?.message || 'Could not start microphone recording.';
}
