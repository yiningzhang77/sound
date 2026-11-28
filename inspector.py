#!/usr/bin/env python3
"""Sound v1 offline inspector. ASR and independent phone hypotheses, not APA.
Reuses AAE; output is self-contained HTML and evidence JSON. No network.
"""
import argparse,base64,html,json,re,subprocess,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf
from sphinx_backend import decode,dictionary

def edit(a,b):
    # Sequence alignment only; no probabilistic interpretation or diagnosis.
    n,m=len(a),len(b); d=np.zeros((n+1,m+1),int); d[:,0]=np.arange(n+1);d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(a[i-1]!=b[j-1]))
    i,j=n,m; ops=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(a[i-1]!=b[j-1]):ops.append({'expected':a[i-1],'heard':b[j-1],'kind':'match' if a[i-1]==b[j-1] else 'substitution candidate'});i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1:ops.append({'expected':a[i-1],'heard':None,'kind':'deletion candidate'});i-=1
        else:ops.append({'expected':None,'heard':b[j-1],'kind':'insertion candidate'});j-=1
    return int(d[n,m]),ops[::-1]

def enrich(words,phones,frames,dict_,known=False):
    out=[]
    for w in words:
        a,b=w['start'],w['end']; token=re.sub(r'\(\d+\)$','',w['token']); expected=dict_.get(token,[])
        # Assign by midpoint; boundary uncertainty is explicitly retained.
        ph=[p for p in phones if a<=(p['start']+p['end'])/2<b]; seq=[p['token'] for p in ph]
        lexical=[x for x in seq if not x.startswith('+')]; opts=[(edit(e,lexical),e) for e in expected]; best=min(opts,key=lambda z:z[0][0]) if opts else None
        q=frames[(frames.time_s>=a)&(frames.time_s<b)]; f=q.f0_qc_hz.dropna(); valid=f.to_numpy();
        out.append(dict(w,text=token,expected_variants=expected,phone_hypotheses=ph,comparison=best[0][1] if best else [],comparison_reference=best[1] if best else None,word_identity='ASR hypothesis',accuracy=None,acoustic={'duration_s':round(b-a,3),'median_hz':round(float(np.median(valid)),2) if len(valid) else None,'voiced_frames':len(valid),'qc_flags':int(q.qc_flag.sum()),'mean_rms_dbfs':round(float(q.rms_dbfs.mean()),1) if len(q) else None}))
    return out

def groups(words):
    out=[]; cur=[]
    for w in words:
        if cur and (w['start']-cur[-1]['end']>.85 or len(cur)>=12 or w['end']-cur[0]['start']>10):out.append(cur);cur=[]
        cur.append(w)
    if cur:out.append(cur)
    return out

def jsdata(x):return json.dumps(x,ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
def render(out,data,audio):
    audio64=base64.b64encode(audio.read_bytes()).decode(); doc=Path(__file__).with_name('inspector_template.html').read_text();out.write_text(doc.replace('__DATA__',jsdata(data)).replace('__AUDIO__',audio64),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('audio',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--channel',type=int,default=0);p.add_argument('--raw-cache',type=Path,help='optional earlier word/phone JSON, only if source hash and channel match');p.add_argument('--known-text',help='for a controlled sample only; not a forced alignment');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ac=a.out/'acoustic';subprocess.run([sys.executable,str(Path(__file__).with_name('acoustic_engine.py')),str(a.audio),'--out',str(ac),'--channel',str(a.channel)],check=True)
    x,sr=sf.read(ac/'decoded_16k.wav',always_2d=True); x=x[:,a.channel]; wav=a.out/'selected.wav';sf.write(wav,x,sr); digest=hashlib.sha256(a.audio.read_bytes()).hexdigest()
    if a.raw_cache:
        raw=json.loads(a.raw_cache.read_text());assert raw.get('source_sha256')==digest and raw.get('channel')==a.channel
    else:raw={'source_sha256':digest,'channel':a.channel,'words':decode(x,'word'),'phones':decode(x,'phone')}
    (a.out/'raw_sphinx.json').write_text(json.dumps(raw,indent=2));frames=pd.read_csv(ac/'frames.csv'); words=enrich(raw['words'],raw['phones'],frames,dictionary());
    series=[[round(float(r.time_s),3),round(float(r.f0_qc_hz),2) if np.isfinite(r.f0_qc_hz) else None] for r in frames.itertuples()]
    data={'name':a.audio.name,'source_sha256':digest,'duration':len(x)/sr,'channel':a.channel,'engine':'PocketSphinx legacy C API + CMUdict + Praat','known_text':a.known_text,'notes':'ASR and phone hypotheses are unverified; comparison is not a pronunciation score. No reference voice; no target curve.','words':words,'groups':groups(words),'f0':series}
    (a.out/'diagnostics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));render(a.out/'report.html',data,wav); print(f'{len(words)} word candidates / {len(raw["phones"])} phone candidates; {len(data["groups"])} navigable groups; {len(series)} F0 frames')
if __name__=='__main__':main()
