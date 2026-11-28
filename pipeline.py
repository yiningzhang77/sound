#!/usr/bin/env python3
"""Local, evidence-gated pronunciation report. See README for model setup."""
import argparse, html, json, math, sys, subprocess, hashlib, importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

H=lambda x:html.escape(str(x),quote=True)
def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)),encoding='utf-8')
def finite(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x)
def prob(x): return float(x) if finite(x) and 0<=x<=1 else None
def timing(obj,duration):
    a,b=obj.get('start'),obj.get('end')
    return [float(a),float(b)] if finite(a) and finite(b) and 0<=a<b<=duration+.025 else None

def adapt_pronunciada(raw,duration):
    quality=raw.get('audio') or {}; words=[]
    reliable=not quality.get('retry_recommended',False) and quality.get('issues')==[]
    # Treat text mismatch / omissions conservatively; do not turn absent words into pronunciation faults.
    if any(w.get('omitted') for w in raw.get('words',[])): reliable=False
    for w in raw.get('words',[]):
        phones=[{'expected':p.get('ipa'),'heard':p.get('heard'),'accept_prob':prob(p.get('prob')),'interval':timing(p,duration)} for p in w.get('phones',[])]
        syllables=[{'text':s.get('text'),'stress_expected':s.get('stress_expected'),'stress_accept_prob':prob(s.get('stress_prob')),'interval':timing(s,duration)} for s in w.get('syllables',[])]
        words.append({'text':w['text'],'accept_prob':prob(w.get('prob')),'interval':timing(w,duration),'missing':bool(w.get('omitted')),'phones':phones,'syllables':syllables,'status':'review' if prob(w.get('prob')) is not None and w['prob']<.7 else 'not_flagged'})
    return {'engine':'pronunciada','mode':'read','reliable':reliable,'words':words,'notes':raw.get('warnings',[])+(['Model audio quality or text match needs review'] if not reliable else []),'metric':'Model-estimated acceptance probability, not percentage correct','scores':raw.get('scores',{})}

def adapt_openpronounce(raw,duration):
    free=raw.get('mode')=='free'; diff=raw.get('differences') or {}; words=[]
    reliable=raw.get('reliable') is True and (free or (diff.get('alignment') or {}).get('reliable') is True)
    for w in (raw.get('words',[]) if free else diff.get('words',[])):
        confidence=prob(w.get('confidence')); missing=bool(w.get('missing')); guessed=bool(w.get('guessed'))
        # In read mode confidence means rejection; in free mode it means unclear, not a score.
        score=1-confidence if not free and confidence is not None and not guessed and not missing else None
        phones=[] if free else [{'expected':p.get('expected'),'heard':p.get('heard'),'reject_prob':prob(p.get('confidence')),'interval':timing(p,duration)} for p in w.get('phones',[])]
        words.append({'text':w.get('word','?'),'accept_prob':score,'interval':timing(w,duration),'missing':missing,'guessed':guessed,'phones':phones,'syllables':[],'status':'unclear' if free and w.get('unclear') else ('review' if not free and w.get('mispronounced') else 'not_flagged')})
    return {'engine':'openpronounce','mode':'free' if free else 'read','reliable':reliable,'words':words,'notes':raw.get('reasons',[]),'metric':'100 × (1 − model rejection probability); not percentage correct' if not free else 'Unclear-word flag only; no per-word accuracy score','scores':raw.get('scores') or {},'transcript':raw.get('transcribe')}

def score(backend,wav,txt):
    if backend=='pronunciada':
        import pronunciada
        if not txt: raise ValueError('Pronunciada requires a verified reference text')
        r=pronunciada.Scorer('en',precision='int8',strictness=.5).score(str(wav),txt)
        return r.to_dict(),md.version('pronunciada')
    if backend=='openpronounce':
        from openpronounce import assess,load_audio
        # Disable legacy synthetic reference and interpolated contours; use AAE instead.
        kwargs={'lang':'en'}
        if txt: kwargs.update(acoustic=False,prosody=False,use_phone_model=True)
        return assess(load_audio(str(wav)),txt or None,**kwargs),md.version('openpronounce')
    raise ValueError('Unknown backend')

def path_for(t,f,xmap,ymap):
    parts=[]; prev=None
    for a,b in zip(t,f):
        if not finite(float(b)) or (prev is not None and a-prev>.016): prev=None
        if not finite(float(b)): continue
        parts.append(('M' if prev is None else 'L')+f'{xmap(a):.2f},{ymap(b):.2f}'); prev=a
    return ' '.join(parts)

def pitch_svg(fr,a,b,words=None,reference=None):
    # Real time axis; reference in independent panel, no visual claim of word equivalence.
    W=820; left=60; right=800; top=18; bot=164; f=fr.f0_qc_hz.to_numpy(float); t=fr.time_s.to_numpy(float); mask=(t>=a)&(t<=b); t=t[mask]; f=f[mask]
    good=f[np.isfinite(f)]; mid=float(np.median(good)) if len(good) else None
    if not mid: return '<p>No valid voiced F0 in this interval.</p>'
    st=12*np.log2(f/mid); lo=min(-6,float(np.nanmin(st))); hi=max(6,float(np.nanmax(st))); X=lambda z:left+(z-a)/(b-a)*(right-left); Y=lambda z:bot-(z-lo)/(hi-lo)*(bot-top)
    grid=''.join(f'<line x1="{left}" x2="{right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#dededb"/><text x="{left-8}" y="{Y(v)+4:.1f}" text-anchor="end">{v:+g}</text>' for v in [-6,-3,0,3,6] if lo<=v<=hi)
    labels=''
    for i in range(6):
        x=a+(b-a)*i/5; labels+=f'<text x="{X(x):.1f}" y="185" text-anchor="middle">{x:.1f}s</text>'
    if words:
        for i,w in enumerate(words):
            if not w.get('interval'): continue
            s,e=w['interval']; x=X(a+(s+e)/2); labels+=f'<text x="{x:.1f}" y="{208+18*(i%2)}" text-anchor="middle">{H(w["text"])}</text>'
    path=path_for(t,st,X,Y)
    return f'<svg viewBox="0 0 {W} 250" role="img" aria-label="Measured pitch relative to segment median"><g font-size="12" fill="#555">{grid}{labels}<text x="10" y="14">ST</text></g><path d="{path}" fill="none" stroke="{reference or "#b72b34"}" stroke-width="1.7" stroke-linejoin="round"/></svg><small>Median {mid:.1f} Hz. Unvoiced / QC-flagged frames left blank. Time in seconds; pitch in semitones relative to this clip median.</small>'

def aligned_overlay(fr,a,b,words,ref_fr,ref_words):
    """Compare real voiced F0 on word-normalized x-axis; do not fill silence or infer stress."""
    if not words or len(words)!=len(ref_words) or any(x['text'].casefold()!=y['text'].casefold() or not x.get('interval') or not y.get('interval') or x.get('missing') or y.get('missing') or x.get('guessed') or y.get('guessed') for x,y in zip(words,ref_words)):
        return None
    if any(u['interval'][1]>v['interval'][0]+.025 for seq in (words,ref_words) for u,v in zip(seq,seq[1:])): return None
    def build(frame,offset,ws):
        ts=frame.time_s.to_numpy(float)-offset; fs=frame.f0_qc_hz.to_numpy(float)
        valid=np.isfinite(fs)&(ts>=ws[0]['interval'][0])&(ts<=ws[-1]['interval'][1]);
        if not valid.any(): return None
        ref=float(np.median(fs[valid])); chunks=[]
        for i,w in enumerate(ws):
            x,y=w['interval']; m=(ts>=x)&(ts<=y); f=fs[m]; t=ts[m]; chunks.append((i+(t-x)/(y-x),12*np.log2(f/ref)))
        return ref,chunks
    l=build(fr,a,words); r=build(ref_fr,0,ref_words)
    if not l or not r:return None
    n=len(words); X=lambda x:60+x/n*740
    # fixed shared semitone axis with bounds expanded to observed range
    vals=np.concatenate([f for z in (l,r) for _,f in z[1]]); vals=vals[np.isfinite(vals)]; lo=min(-6,float(vals.min())); hi=max(6,float(vals.max())); Y=lambda y:164-(y-lo)/(hi-lo)*146
    paths=[]
    for color,z in (('#b72b34',l),('#117742',r)):
        for xx,ff in z[1]:
            # Adjacent samples in a word can be > .016 normalized units; use native sequence continuity and NaNs.
            d=[]; active=False
            for x,f in zip(xx,ff):
                if not np.isfinite(f):active=False;continue
                d.append(('L' if active else 'M')+f'{X(x):.2f},{Y(f):.2f}');active=True
            paths.append(f'<path d="{" ".join(d)}" fill="none" stroke="{color}" stroke-width="1.7"/>')
    labels=''.join(f'<text x="{X(i+.5):.1f}" y="{187+16*(i%2)}" text-anchor="middle">{H(w["text"])}</text>' for i,w in enumerate(words)); grid=''.join(f'<line x1="60" x2="800" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#dededb"/><text x="50" y="{Y(v)+4:.1f}" text-anchor="end">{v:+g}</text>' for v in [-6,-3,0,3,6]); boundaries=''.join(f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="18" y2="164" stroke="#ddd" stroke-dasharray="3 4"/>' for i in range(n+1))
    return f'<svg viewBox="0 0 820 225"><g font-size="12" fill="#555">{grid}{boundaries}{labels}</g>{"".join(paths)}</svg><small>Red: learner, green: separately recorded reference; both measured with Praat. Each word is independently normalized in time, each voice to its own median (ST); raw durations remain in JSON. Model timing, not manual phoneme alignment. Not an accuracy score.</small>'

def render(out,source,frames,items,summary,notes):
    import base64
    css='''*{box-sizing:border-box}body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f0;color:#202724}main{max-width:920px;margin:auto;padding:25px}header{border-bottom:3px solid #244c40;padding-bottom:12px}h1{font-size:32px}h2{font-size:25px;line-height:1.35}h3{font-weight:600}.eyebrow{letter-spacing:.12em;color:#65716b;font-size:12px;text-transform:uppercase}section{background:white;border:1px solid #e1e1db;border-radius:18px;padding:22px;margin:20px 0}.words{display:flex;flex-wrap:wrap;gap:9px}.word{border-radius:10px;background:#f2f3ef;padding:10px 14px;min-width:82px;text-align:center;max-width:100%;overflow-wrap:anywhere}.word b{display:block;font-size:24px}.good{color:#117742}.bad{color:#b72b34}.neutral{color:#737773}table{width:100%;border-collapse:collapse}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd;overflow-wrap:anywhere}svg{width:100%;height:auto}small{color:#626862}audio{width:100%}.notice{border-left:3px solid #9c7851;padding:8px 12px;background:#faf5ec}button{background:white;border:1px solid #aaa;border-radius:8px;padding:7px;cursor:pointer}hr{border:0;border-top:1px solid #ddd;margin:24px 0}@media(max-width:500px){main{padding:12px}section{padding:14px}h1{font-size:26px}td,th{font-size:13px}}'''
    parts=[f'<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pronunciation Lab</title><style>{css}</style><main><header><p class="eyebrow">Pronunciation lab / reproducible diagnostic</p><h1>Pronunciation & Prosody</h1><p>{H(source)}</p></header><p>{H(summary)}</p><div class="notice">{H(notes)}</div>']
    for i,item in enumerate(items,1):
        a,b=item['start'],item['end']; d=item.get('diagnostic'); label=item.get('text') or 'Unverified time window'; verified=bool(d and d.get('reliable') and item.get('text_verified') and item.get('speaker_verified'))
        parts += [f'<section><p class="eyebrow">{("Sentence" if item.get("text_verified") else "Window")} {i:02d} / {a:.2f}–{b:.2f}s</p><h2>{H(label)}</h2>']
        if d:
            parts.append(f'<p><small>{H(d["engine"])} · {H(d["metric"])} · {"display eligible" if verified else "unverified / provisional"}</small></p>')
            if d.get('notes'): parts.append('<p class="notice">'+H('; '.join(map(str,d['notes'])))+'</p>')
            parts.append('<div class="words">')
            for w in d['words']:
                p=w['accept_prob'] if verified and not w.get('missing') else None; c='neutral' if p is None else ('good' if p>=.7 else 'bad')
                parts.append(f'<div class="word {c}">{H(w["text"])}<b>{"—" if p is None else round(p*100)}</b><small>{H(w["status"])}</small></div>')
            parts.append('</div>')
            if d['mode']=='free': parts.append('<p>Free speech: unclear words are candidates, not confirmed mispronunciations.</p>')
        else: parts.append('<p class="notice">Word scores unavailable — '+H(item.get('backend_status','no pronunciation model result / reviewed transcript'))+'</p>')
        parts.append('<hr><h3>Phoneme Diagnosis</h3>')
        rows=[]
        if verified:
            for w in d['words']:
                if w.get('missing') or w.get('guessed'): continue
                for p in w['phones']:
                    heard=p.get('heard'); ep=p.get('expected'); score=p.get('accept_prob'); reject=p.get('reject_prob'); inter=p.get('interval')
                    if ep is None or not inter or not ((score is not None and score<.7) or (reject is not None and reject>=.5)):continue
                    rows.append(f'<tr><td>{H(w["text"])}</td><td class="good">/{H(ep)}/</td><td class="bad">{H("unknown" if heard is None else "possible omission" if heard=="" else "/"+heard+"/")}</td><td>{a+inter[0]:.2f}–{a+inter[1]:.2f}s</td></tr>')
        parts.append('<table><tr><th>Word</th><th>Expected</th><th>Model heard</th><th>Time</th></tr>'+''.join(rows)+'</table><small>Model candidates, not confirmed errors. Review connected-speech variants and audio before correction.</small>' if rows else '<p>No verified phone-level diagnosis available.</p>')
        parts.append('<hr><h3>Prosody Diagnosis</h3>'+pitch_svg(frames,a,b,d['words'] if verified else None))
        overlay=None
        if verified and item.get('reference_frames') and item.get('reference_diagnostic',{}).get('reliable'):
            overlay=aligned_overlay(frames,a,b,d['words'],pd.read_csv(item['reference_frames']),item['reference_diagnostic']['words'])
        if overlay: parts.append('<h3>Measured reference comparison</h3>'+overlay)
        else: parts.append('<p><small>Red = measured selected-track F0. Green withheld: no verified, aligned recording of the same words. No fabricated target curve.</small></p>')
        parts.append('</section>')
    parts.append('</main></html>'); out.write_text(''.join(parts),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('audio',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--backend',choices=['none','pronunciada','openpronounce'],default='none'); p.add_argument('--manifest',type=Path,help='JSON array of reviewed utterance objects'); p.add_argument('--channel',type=int,default=0); args=p.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    core=Path(__file__).with_name('acoustic_engine.py'); acoustic=out/'acoustic'; subprocess.run([sys.executable,str(core),str(args.audio),'--out',str(acoustic),'--channel',str(args.channel)],check=True)
    frames=pd.read_csv(acoustic/'frames.csv'); wav,sr=sf.read(acoustic/'decoded_16k.wav',always_2d=True); wav=wav[:,args.channel]; dur=len(wav)/sr
    items=json.loads(args.manifest.read_text()) if args.manifest else [{'start':float(a),'end':min(float(a+20),dur),'text_verified':False,'speaker_verified':False} for a in np.arange(0,dur,20)]
    for i,item in enumerate(items,1):
        a,b=item['start'],item['end']; assert 0<=a<b<=dur+.001
        if args.backend=='none':continue
        if not item.get('speaker_verified') or item.get('overlap') is not False: item['backend_status']='blocked: verify speaker and no overlap';continue
        txt=item.get('text') if item.get('text_verified') else None
        if args.backend=='pronunciada' and not txt: item['backend_status']='blocked: verified transcript required';continue
        clip=out/f'clip_{i:03d}.wav'; sf.write(clip,wav[round(a*sr):round(b*sr)],sr)
        try:
            raw,version=score(args.backend,clip,txt); dump(out/f'raw_{i:03d}.json',raw); d=(adapt_pronunciada if args.backend=='pronunciada' else adapt_openpronounce)(raw,b-a); d['version']=version; item['diagnostic']=d; item['backend_status']='completed'
            if txt and item.get('reference_audio') and item.get('reference_verified') is True:
                ref=Path(item['reference_audio']); ref=ref if ref.is_absolute() else args.manifest.parent/ref
                ro=out/f'reference_{i:03d}'; subprocess.run([sys.executable,str(core),str(ref),'--out',str(ro),'--channel',str(item.get('reference_channel',0))],check=True)
                rw,rr=sf.read(ro/'decoded_16k.wav',always_2d=True); refclip=ro/'reference_clip.wav'; sf.write(refclip,rw[:,item.get('reference_channel',0)],rr)
                rraw,rver=score(args.backend,refclip,txt); dump(ro/'raw.json',rraw); rd=(adapt_pronunciada if args.backend=='pronunciada' else adapt_openpronounce)(rraw,len(rw)/rr); rd['version']=rver; item['reference_diagnostic']=rd; item['reference_frames']=str(ro/'frames.csv'); item['reference_sha256']=hashlib.sha256(ref.read_bytes()).hexdigest()
        except Exception as ex: item['backend_status']=f'failed: {type(ex).__name__}: {ex}'
    dump(out/'diagnostics.json',{'source':str(args.audio),'sha256':hashlib.sha256(args.audio.read_bytes()).hexdigest(),'backend':args.backend,'channel':args.channel,'items':items})
    notes='Acoustic-only: no verified transcript or speaker assignment.' if not args.manifest else 'Scores are displayed only when the reviewed text, speaker, and backend quality gates pass.'
    render(out/'report.html',args.audio.name,frames,items,f'{dur:.3f} seconds · channel {args.channel} · requested engine {args.backend}',notes)
    print(out/'report.html')
if __name__=='__main__':main()
