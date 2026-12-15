import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

const base = new URL('./', self.location.href).href;
const realFetch = self.fetch.bind(self);

// Models hosted on this site may be split into parts (models/parts.json); join them on request.
let parts = null;
self.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : (input.url || String(input));
  if (url.startsWith(base + 'models/')) {
    if (!parts) { try { parts = await (await realFetch(base + 'models/parts.json')).json(); } catch (e) { parts = {}; } }
    for (const name in parts) {
      if (url.endsWith(name)) {
        const blobs = [];
        for (const p of parts[name]) {
          const r = await realFetch(new URL(p, base + 'models/').href);
          if (!r.ok) throw new Error('Model dosyası yüklenemedi: ' + p);
          blobs.push(await r.blob());
        }
        return new Response(new Blob(blobs), { headers: { 'Content-Type': 'application/octet-stream' } });
      }
    }
  }
  return realFetch(input, init);
};

env.allowLocalModels = true;
env.localModelPath = base + 'models/';
env.useBrowserCache = true;

// Speech models. "local" ones live in this site's models/ folder.
const ASR = {
  'whisper-small': { id: 'Xenova/whisper-small', dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' } },
  'whisper-base': { id: 'Xenova/whisper-base', dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' } },
  'whisper-kurmanji': { id: 'whisper-kurmanji', dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' } },
};
const MT_ID = 'Xenova/nllb-200-distilled-600M';
const NLLB = {
  turkish: 'tur_Latn', english: 'eng_Latn', kurmanji: 'kmr_Latn', arabic: 'arb_Arab', german: 'deu_Latn',
  persian: 'pes_Arab', russian: 'rus_Cyrl', french: 'fra_Latn', azerbaijani: 'azj_Latn', spanish: 'spa_Latn',
};

let cur = null, curKey = '';
async function use(key, make) {
  if (cur && curKey === key) return cur;
  if (cur) { try { await cur.dispose(); } catch (e) {} cur = null; curKey = ''; }
  cur = await make(); curKey = key;
  return cur;
}
const progress = (label) => {
  const seen = {};
  return (p) => {
    if (p.status === 'progress' && p.total) {
      seen[p.file] = [p.loaded, p.total];
      let l = 0, t = 0;
      for (const k in seen) { l += seen[k][0]; t += seen[k][1]; }
      self.postMessage({ type: 'load', label, loaded: l, total: t });
    }
  };
};

// Remove runaway repeats and known false captions.
function clean(t) {
  t = t.trim();
  for (let k = 0; k < 3; k++) t = t.replace(/(.{2,60}?)(?:[\s,.!?]*\1){2,}/gu, '$1');
  t = t.replace(/Altyaz[ıi]\s*M\.?\s*K\.?/giu, '');
  return t.replace(/\s{2,}/g, ' ').trim();
}

self.onmessage = async (e) => {
  const { audio, src, tgt, model } = e.data;
  try {
    const kurd = src === 'kurmanji';
    const asrKey = kurd ? 'whisper-kurmanji' : (model || 'whisper-small');
    const spec = ASR[asrKey];
    // English target: Whisper translates directly. Unknown source + other target: go through English.
    const viaWhisper = !kurd && tgt && tgt !== src && (tgt === 'english' || !src);
    const task = viaWhisper ? 'translate' : 'transcribe';
    const textLang = viaWhisper ? 'english' : (src || '');
    const needMT = !!tgt && tgt !== textLang && !(viaWhisper && tgt === 'english');

    const t = await use(asrKey, () => pipeline('automatic-speech-recognition', spec.id, {
      dtype: spec.dtype, device: 'wasm', progress_callback: progress('Konuşma modeli'),
    }));
    self.postMessage({ type: 'ready' });

    const sr = 16000, win = 28 * sr;
    const n = Math.max(1, Math.ceil(audio.length / win));
    const texts = [];
    for (let i = 0; i < n; i++) {
      const slice = audio.subarray(i * win, Math.min(audio.length, (i + 1) * win));
      let text = '';
      if (slice.length >= sr / 2) {
        const opts = { task, max_new_tokens: 120, no_repeat_ngram_size: 4, repetition_penalty: 1.15 };
        if (src && !kurd) opts.language = src;
        const out = await t(slice, opts);
        text = clean(out.text || '');
      }
      texts[i] = text;
      self.postMessage({ type: 'chunk', index: i, count: n, start: i * 28, text, final: !needMT });
    }

    if (needMT && NLLB[tgt] && NLLB[textLang]) {
      self.postMessage({ type: 'phase', text: 'Çeviri modeli hazırlanıyor…' });
      const mt = await use('mt', () => pipeline('translation', MT_ID, {
        dtype: 'q8', device: 'wasm', progress_callback: progress('Çeviri modeli'),
      }));
      for (let i = 0; i < n; i++) {
        let out = '';
        if (texts[i]) {
          const sentences = texts[i].match(/[^.!?…]+[.!?…]*/gu) || [texts[i]];
          const res = [];
          for (const s of sentences) {
            if (!s.trim()) continue;
            const r = await mt(s.trim(), { src_lang: NLLB[textLang], tgt_lang: NLLB[tgt], max_new_tokens: 200 });
            res.push((r[0] && r[0].translation_text) || '');
          }
          out = clean(res.join(' '));
        }
        self.postMessage({ type: 'tchunk', index: i, count: n, text: out });
      }
    } else if (needMT) {
      self.postMessage({ type: 'phase', text: 'Bu dil çifti için çeviri yok; metin videonun dilinde.' });
    }
    self.postMessage({ type: 'done' });
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
