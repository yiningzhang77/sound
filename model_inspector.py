"""Sound v0.2: real-model bridge; never infer pronunciation scores from ASR or F0."""
import argparse, base64, hashlib, html, json, math, re, subprocess, sys
from pathlib import Path
import pandas as pd
import soundfile as sf
from pipeline import score, adapt_pronunciada, adapt_openpronounce, pitch_svg


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def words_of(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold().replace('’', "'"))


def normalize(raw, backend, duration, text=None):
    d = (adapt_pronunciada if backend == 'pronunciada' else adapt_openpronounce)(raw, duration)
    words = d['words']
    reasons = []
    if not d['reliable']: reasons.append('Backend quality or alignment gate failed')
    if not words: reasons.append('No word results')
    if d['mode'] == 'read' and (not text or words_of(text) != words_of(' '.join(w['text'] for w in words))):
        reasons.append('Reference and model word sequence differ')
    prev = 0
    for w in words:
        span = w.get('interval')
        if w.get('missing') or w.get('guessed') or not span or span[0] < prev - .025:
            reasons.append('Missing, guessed, or inconsistent word alignment')
        if span: prev = span[1]
        for key in ('phones', 'syllables'):
            for unit in w.get(key, []):
                t = unit.get('interval')
                if t and (not span or t[0] < span[0] - .04 or t[1] > span[1] + .04):
                    unit['interval'] = None
                    unit['timing_warning'] = 'Outside parent word; playback withheld'
    if d['mode'] == 'free': reasons.append('Free speech: unclear-word hypotheses only')
    d['display_eligible'] = not reasons
    d['gate_reasons'] = list(dict.fromkeys(reasons))
    for w in words:
        w['display_score'] = round(w['accept_prob'] * 100) if d['display_eligible'] and w['accept_prob'] is not None else None
    return d


def render(path, wav, frames, d, synthetic=False):
    H = lambda x: html.escape(str(x), quote=True)
    def play(span):
        if not span: return ''
        return f'<button type="button" data-a="{span[0]:.5f}" data-b="{span[1]:.5f}">▶ Listen</button>'
    def value(p): return '—' if p is None else str(round(p * 100))
    gate = d.get('display_eligible', False)
    header = 'Synthetic engineering fixture — not a human pronunciation benchmark.' if synthetic else 'Private local analysis. Model hypotheses require listening review.'
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sound v0.2 preview</title><style>body{font:16px system-ui;max-width:900px;margin:24px auto;padding:0 16px;color:#202824}details{border:1px solid #ddd;border-radius:12px;padding:12px;margin:10px 0}summary{cursor:pointer;font-size:20px;font-weight:600}button{margin:6px;padding:6px}audio,svg{width:100%}td,th{text-align:left;padding:8px;overflow-wrap:anywhere}table{width:100%;border-collapse:collapse}td{border-top:1px solid #ddd}.good{color:#08783e}.bad{color:#b32626}.note{background:#f4f2ed;padding:12px} </style><h1>Sound · Pronunciation Inspector</h1>', f'<p class="note">{H(header)} {H(d.get("metric", ""))}</p>', '<audio id="audio" controls preload="metadata" src="data:audio/wav;base64,' + base64.b64encode(Path(wav).read_bytes()).decode() + '"></audio>', f'<p>{H(d.get("engine", ""))} · {H(d.get("version", ""))} · {H("Model output eligible for review" if gate else "; ".join(d.get("gate_reasons", [])))}</p>']
    for w in d['words']:
        s = w['display_score']; cls = 'good' if s is not None and s >= 70 else 'bad' if s is not None else ''
        parts.append(f'<details><summary>{H(w["text"])} <span class="{cls}">{s if s is not None else "—"}</span></summary>{play(w.get("interval"))}<p>{H(w.get("status"))}</p>')
        parts.append('<h3>Phoneme evidence</h3><table><tr><th>Expected</th><th>Heard candidate</th><th>Model metric</th><th>Audio</th></tr>')
        for p in w.get('phones', []):
            metric = ('accept ' + value(p.get('accept_prob'))) if 'accept_prob' in p else ('reject ' + value(p.get('reject_prob')))
            heard = p.get('heard'); heard = 'not supplied' if heard is None else 'possible omission' if heard == '' else heard
            parts.append(f'<tr><td>{H(p.get("expected"))}</td><td>{H(heard) if gate else "withheld"}</td><td>{H(metric) if gate else "—"}</td><td>{play(p.get("interval"))}</td></tr>')
        parts.append('</table><h3>Lexical stress</h3>')
        for p in w.get('syllables', []):
            parts.append(f'<p>{H(p.get("text"))} · expected {H(p.get("stress_expected"))} · model acceptance {value(p.get("stress_accept_prob")) if gate else "—"} {play(p.get("interval"))}</p>')
        if w.get('interval'): parts.append(pitch_svg(frames, *w['interval']))
        parts.append('</details>')
    parts.append('<h2>Measured utterance F0</h2>'); parts.append(pitch_svg(frames, 0, d['duration_s'], d['words'] if gate else None))
    parts.append('<p>Red = measured F0. Green withheld until a same-text reference is verified. No curve-based score.</p><script>const a=document.getElementById("audio");let end=null;a.addEventListener("timeupdate",()=>{if(end!==null&&a.currentTime>=end){a.pause();end=null}});document.querySelectorAll("button[data-a]").forEach(b=>b.onclick=()=>{end=Number(b.dataset.b);a.currentTime=Number(b.dataset.a);a.play().catch(()=>{end=null})});</script></html>')
    Path(path).write_text(''.join(parts), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(); p.add_argument('audio', type=Path); p.add_argument('--out', type=Path, required=True); p.add_argument('--backend', choices=['pronunciada','openpronounce'], required=True); p.add_argument('--text'); p.add_argument('--verified-single-speaker', action='store_true'); p.add_argument('--synthetic-fixture', action='store_true'); a=p.parse_args()
    if not a.verified_single_speaker: p.error('Confirm selected audio contains one speaker and no overlap')
    if a.backend == 'pronunciada' and not a.text: p.error('Verified English target required')
    a.out.mkdir(parents=True, exist_ok=True)
    status={'backend':a.backend,'source_sha256':digest(a.audio),'synthetic_fixture':a.synthetic_fixture,'state':'started'}
    def save(): (a.out/'status.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        ac=a.out/'acoustic'; subprocess.run([sys.executable,str(Path(__file__).with_name('acoustic_engine.py')),str(a.audio),'--out',str(ac),'--channel','0'],check=True)
        x,sr=sf.read(ac/'decoded_16k.wav',always_2d=True); wav=a.out/'selected.wav'; sf.write(wav,x[:,0],sr); duration=len(x)/sr
        raw,version=score(a.backend,wav,a.text); (a.out/'raw_model.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2,default=str))
        d=normalize(raw,a.backend,duration,a.text); d.update(version=version,duration_s=duration,source_sha256=status['source_sha256'])
        (a.out/'diagnostics.json').write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))
        render(a.out/'report.html',wav,pd.read_csv(ac/'frames.csv'),d,a.synthetic_fixture)
        status.update(state='inference_returned',version=version,words=len(d['words']),phones=sum(len(w['phones']) for w in d['words']),display_eligible=d['display_eligible'],gate_reasons=d['gate_reasons']); save()
        if not d['words']: raise RuntimeError('No words returned')
    except Exception as e:
        status.update(state='failed',error=f'{type(e).__name__}: {e}'); save(); raise

if __name__ == '__main__': main()
