import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

// Models download from Hugging Face on first use and are kept in the browser cache.
env.allowLocalModels = false;
env.useBrowserCache = true;

const IDS = { 'whisper-small': 'Xenova/whisper-small', 'whisper-base': 'Xenova/whisper-base' };
let asr = null, asrModel = '';

async function load(model) {
  if (asr && asrModel === model) return asr;
  if (asr) { try { await asr.dispose(); } catch (e) {} asr = null; }
  const seen = {};
  asr = await pipeline('automatic-speech-recognition', IDS[model] || IDS['whisper-base'], {
    dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' },
    device: 'wasm',
    progress_callback: (p) => {
      if (p.status === 'progress' && p.total) {
        seen[p.file] = [p.loaded, p.total];
        let l = 0, t = 0;
        for (const k in seen) { l += seen[k][0]; t += seen[k][1]; }
        self.postMessage({ type: 'load', loaded: l, total: t });
      }
    },
  });
  asrModel = model;
  return asr;
}

// Remove runaway repeats (the same word or phrase over and over).
function clean(t) {
  t = t.trim();
  for (let k = 0; k < 3; k++) t = t.replace(/(.{2,60}?)(?:[\s,.!?]*\1){2,}/gu, '$1');
  t = t.replace(/Altyaz[ıi]\s*M\.?\s*K\.?/giu, '');
  return t.replace(/\s{2,}/g, ' ').trim();
}

self.onmessage = async (e) => {
  const { audio, lang, model } = e.data;
  try {
    const t = await load(model || 'whisper-base');
    self.postMessage({ type: 'ready' });
    const sr = 16000, win = 28 * sr;
    const n = Math.max(1, Math.ceil(audio.length / win));
    for (let i = 0; i < n; i++) {
      const slice = audio.subarray(i * win, Math.min(audio.length, (i + 1) * win));
      if (slice.length < sr / 2) continue;
      const opts = { task: 'transcribe', max_new_tokens: 120, no_repeat_ngram_size: 4, repetition_penalty: 1.15 };
      if (lang) opts.language = lang;
      const out = await t(slice, opts);
      self.postMessage({ type: 'chunk', index: i, count: n, start: i * 28, text: clean(out.text || '') });
    }
    self.postMessage({ type: 'done' });
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
