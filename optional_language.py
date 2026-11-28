#!/usr/bin/env python3
"""Optional local model adapters. Requires separately installed models/tools; no model download by this script."""
import argparse, json, subprocess, shutil
from pathlib import Path
import pandas as pd
import soundfile as sf
import numpy as np

def transcribe(audio,model,out,language):
    from faster_whisper import WhisperModel
    model=WhisperModel(str(model),device='cpu',compute_type='int8',local_files_only=True)
    segments,info=model.transcribe(str(audio),language=language,word_timestamps=True,condition_on_previous_text=False)
    rows=[]; seg=[]
    for s in segments:
        seg.append(dict(start_s=s.start,end_s=s.end,text=s.text,avg_logprob=s.avg_logprob,no_speech_prob=s.no_speech_prob,reviewed=False))
        for w in s.words or []: rows.append(dict(start_s=w.start,end_s=w.end,word=w.word,probability=w.probability,reviewed=False))
    pd.DataFrame(rows,columns=['start_s','end_s','word','probability','reviewed']).to_csv(out/'asr_words_candidates.csv',index=False)
    pd.DataFrame(seg).to_csv(out/'asr_segments_candidates.csv',index=False)
    (out/'asr_meta.json').write_text(json.dumps({'language':info.language,'language_probability':info.language_probability,'status':'automatic candidates; not verbatim verified or forced alignment'},indent=2))

def diarize(audio,model,out):
    from pyannote.audio import Pipeline
    # This adapter targets pyannote.audio 4.x. Local pipeline and all referenced weights must be available.
    pipeline=Pipeline.from_pretrained(str(model))
    result=pipeline(str(audio)); ann=result.speaker_diarization
    rows=[dict(start_s=float(turn.start),end_s=float(turn.end),speaker=str(label),reviewed=False) for turn,_,label in ann.itertracks(yield_label=True)]
    for r in rows: r['overlap']=any(s['speaker']!=r['speaker'] and min(s['end_s'],r['end_s'])>max(s['start_s'],r['start_s']) for s in rows)
    pd.DataFrame(rows,columns=['start_s','end_s','speaker','reviewed','overlap']).to_csv(out/'diarization_candidates.csv',index=False)

def align(audio,manifest,dictionary,acoustic,out,channel):
    from praatio import textgrid
    if not shutil.which('mfa'): raise RuntimeError('MFA CLI not installed')
    x,sr=sf.read(audio,always_2d=True); x=x[:,channel]; duration=len(x)/sr
    rows=pd.read_csv(manifest).fillna(''); corpus=out/'corpus'; aligned=out/'aligned'; corpus.mkdir(); clips={}
    for i,r in enumerate(rows.itertuples()):
        if str(r.track)!=f'ch{channel}' or str(r.reviewed).lower() not in ('true','1','yes') or str(r.overlap).lower() not in ('false','0','no') or not str(r.transcript).strip() or str(r.speaker).lower() in ('','unknown','overlap'): continue
        a,b=float(r.start_s),float(r.end_s)
        if not 0<=a<b<=duration: raise ValueError('Invalid reviewed interval')
        lo,hi=round(a*sr),round(b*sr); key=f'clip_{i:04d}'; clips[key]=(lo/sr,hi/sr,str(r.speaker))
        sf.write(corpus/(key+'.wav'),x[lo:hi],sr,subtype='PCM_16'); (corpus/(key+'.lab')).write_text(str(r.transcript),encoding='utf-8')
    if not clips: raise ValueError('No reviewed, nonoverlapping, transcribed segments')
    subprocess.run(['mfa','align',str(corpus),str(dictionary),str(acoustic),str(aligned)],check=True)
    export=[]
    for file in aligned.rglob('*.TextGrid'):
        key=file.stem
        if key not in clips: continue
        start,end,speaker=clips[key]; tg=textgrid.openTextgrid(str(file),includeEmptyIntervals=False)
        for name in tg.tierNames:
            if 'word' not in name.lower() and 'phone' not in name.lower(): continue
            for entry in tg.getTier(name).entries:
                lo,hi,label=entry
                export.append(dict(clip=key,speaker=speaker,tier=name,label=label,start_s=start+lo,end_s=start+hi,within_clip=0<=lo<=hi<=end-start+.02,reviewed=False))
    pd.DataFrame(export,columns=['clip','speaker','tier','label','start_s','end_s','within_clip','reviewed']).to_csv(out/'alignment_candidates.csv',index=False)
    (out/'alignment_meta.json').write_text(json.dumps({'clips':clips,'dictionary':str(dictionary),'acoustic_model':str(acoustic),'missing_clips':sorted(set(clips)-{r['clip'] for r in export}),'status':'word/phone candidates; no syllable inference'},indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['asr','diarize','align']); p.add_argument('audio',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--model',type=Path); p.add_argument('--language'); p.add_argument('--manifest',type=Path); p.add_argument('--dictionary',type=Path); p.add_argument('--acoustic',type=Path); p.add_argument('--channel',type=int,default=0); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if a.mode in ('asr','diarize'):
        if not a.model or not a.model.exists(): p.error('Local model path required')
        if a.mode=='asr': transcribe(a.audio,a.model,a.out,a.language)
        else: diarize(a.audio,a.model,a.out)
    else:
        if not all(v and v.exists() for v in [a.manifest,a.dictionary,a.acoustic]): p.error('Reviewed manifest and local dictionary/acoustic model required')
        align(a.audio,a.manifest,a.dictionary,a.acoustic,a.out,a.channel)
if __name__=='__main__': main()
