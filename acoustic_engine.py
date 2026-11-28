#!/usr/bin/env python3
"""Language-independent acoustic measurements. No inferred transcript or speaker identity."""
import argparse, hashlib, json, math, subprocess, sys, importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import parselmouth
from scipy.ndimage import binary_closing, binary_opening
from scipy.signal import find_peaks
import webrtcvad


def runs(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def db(x): return 20*np.log10(np.maximum(x,1e-10))
def st(f,ref): return 12*np.log2(f/ref)
def pitch(x,sr,floor,ceiling,step=.01):
    p=parselmouth.Sound(x,sampling_frequency=sr).to_pitch(time_step=step,pitch_floor=floor,pitch_ceiling=ceiling)
    f=p.selected_array['frequency'].astype(float); f[f<=0]=np.nan
    return p.xs(),f,p.selected_array['strength'].astype(float)

def nearest(t,ta,fa,tol=.006):
    i=np.clip(np.searchsorted(ta,t),0,len(ta)-1); j=np.maximum(0,i-1)
    i=np.where(abs(ta[j]-t)<abs(ta[i]-t),j,i)
    return np.where(abs(ta[i]-t)<=tol,fa[i],np.nan)

def main():
    p=argparse.ArgumentParser(); p.add_argument('audio',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--channel',default='all',help='all or zero-based channel number or mix'); p.add_argument('--floor',type=float,default=75); p.add_argument('--ceiling',type=float,default=550); p.add_argument('--alt-floor',type=float,default=100); p.add_argument('--alt-ceiling',type=float,default=450); p.add_argument('--vad-mode',type=int,choices=range(4),default=2); p.add_argument('--segments',type=Path,help='Optional reviewed CSV start_s,end_s,speaker,transcript,reviewed,overlap,track'); a=p.parse_args()
    if not (0<a.floor<a.ceiling<8000 and 0<a.alt_floor<a.alt_ceiling<8000): raise ValueError('Invalid pitch bounds')
    a.out.mkdir(parents=True,exist_ok=True)
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(a.audio)])); (a.out/'ffprobe.json').write_text(json.dumps(meta,indent=2))
    raw=a.out/'decoded_native.wav'; subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(a.audio),'-map','0:a:0','-c:a','pcm_f32le',str(raw)],check=True)
    wav=a.out/'decoded_16k.wav'; subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(raw),'-ar','16000','-c:a','pcm_f32le',str(wav)],check=True)
    x,sr=sf.read(wav,always_2d=True); duration=len(x)/sr; n=x.shape[1]; step=.01
    if duration<.15: raise ValueError('Recording too short for configured analysis')
    channel_stats=[]
    for k in range(n):
        channel_stats.append({'channel':k,'rms_dbfs':float(db(np.sqrt(np.mean(x[:,k]**2)))),'peak_dbfs':float(db(np.max(abs(x[:,k])))),'near_full_scale_fraction':float(np.mean(abs(x[:,k])>=.999))})
    pd.DataFrame(channel_stats).to_csv(a.out/'channel_summary.csv',index=False)
    corr=np.corrcoef(x.T) if n>1 else np.array([[1.]])
    pd.DataFrame(corr).to_csv(a.out/'channel_correlation.csv',index=False)
    reviewed=None
    if a.segments:
        reviewed=pd.read_csv(a.segments).fillna(''); req={'start_s','end_s','speaker','transcript','reviewed','overlap','track'}
        if not req.issubset(reviewed.columns): raise ValueError('Missing reviewed segment fields')
        if any(not 0<=float(r.start_s)<float(r.end_s)<=duration+.001 for r in reviewed.itertuples()): raise ValueError('Segment out of bounds')
        reviewed.to_csv(a.out/'provided_segments.csv',index=False)
    tracks={f'ch{k}':x[:,k] for k in range(n)} if a.channel=='all' else ({'mix':x.mean(axis=1)} if a.channel=='mix' else {f'ch{int(a.channel)}':x[:,int(a.channel)]})
    summaries=[]; all_frames=[]; all_intervals=[]; all_peaks=[]; all_segment_stats=[]; all_slopes=[]
    for name,y in tracks.items():
        t,f,strength=pitch(y,sr,a.floor,a.ceiling); ta,fa,_=pitch(y,sr,a.alt_floor,a.alt_ceiling); alt=nearest(t,ta,fa)
        with np.errstate(invalid='ignore',divide='ignore'):
            diff=abs(st(f,alt)); jump=np.r_[np.nan,st(f[1:],f[:-1])]
        disagreement=diff>3; voicing_disagreement=np.isfinite(f)!=np.isfinite(alt); abrupt=abs(jump)>9; octave=np.abs(diff-12)<2
        flagged=disagreement|voicing_disagreement|abrupt
        clean=np.where(flagged,np.nan,f); valid=clean[np.isfinite(clean)]; ref=float(np.median(valid)) if len(valid) else np.nan
        # RMS centered on actual Praat frame centers; no interpolation across unvoiced gaps.
        c=np.rint(t*sr).astype(int); lo=np.maximum(0,c-240); hi=np.minimum(len(y),c+240); cs=np.r_[0,np.cumsum(y*y)]; rms=np.sqrt(np.maximum(0,(cs[hi]-cs[lo])/(hi-lo))); energy=db(rms)
        threshold=float(np.percentile(energy,95)-30); active=energy>threshold; active=binary_closing(active,np.ones(9)); active=binary_opening(active,np.ones(5))
        # WebRTC VAD 30ms nonoverlapping PCM16 frames; last partial frame omitted, not marked silent.
        vad=webrtcvad.Vad(a.vad_mode); pcm=(np.clip(y,-1,1-1/32768)*32768).astype('<i2'); hop=480; count=len(pcm)//hop
        vm=np.array([vad.is_speech(pcm[i*hop:(i+1)*hop].tobytes(),sr) for i in range(count)],dtype=bool)
        def add_intervals(mask,starts,ends,kind,min_d=0):
            for i,j in runs(mask):
                begin=float(starts[i]); end=float(ends[j-1]);
                if end-begin>=min_d: all_intervals.append({'track':name,'kind':kind,'start_s':begin,'end_s':end,'duration_s':end-begin,'speaker':'unknown','reviewed':False})
        starts=np.maximum(0,t-step/2); ends=np.minimum(duration,t+step/2)
        add_intervals(active,starts,ends,'energy_activity_candidate'); add_intervals(~active,starts,ends,'low_energy_candidate',.6)
        vs=np.arange(count)*.03; ve=vs+.03; add_intervals(vm,vs,ve,'vad_speech_candidate'); add_intervals(~vm,vs,ve,'vad_nonspeech_candidate',.6)
        vi=np.floor(t/.03).astype(int); vad_at=np.full(len(t),np.nan); ok=(vi>=0)&(vi<count); vad_at[ok]=vm[vi[ok]].astype(float)
        frame=pd.DataFrame({'track':name,'time_s':t,'f0_raw_hz':f,'f0_alt_hz':alt,'f0_qc_hz':clean,'f0_st_relative':st(clean,ref),'pitch_strength':strength,'rms':rms,'rms_dbfs':energy,'vad_candidate':vad_at,'raw_voiced':np.isfinite(f),'qc_flag':flagged,'parameter_disagreement':disagreement,'voicing_disagreement':voicing_disagreement,'abrupt_jump':abrupt,'octave_candidate':octave,'adjacent_delta_st':jump})
        all_frames.append(frame)
        # Peaks and troughs only within uninterrupted valid runs. Not stress labels.
        for i,j in runs(np.isfinite(clean)):
            if j-i<5: continue
            z=st(clean[i:j],ref)
            if j-i>=10:
                slope=float(np.polyfit(t[i:j]-t[i],z,1)[0])
                all_slopes.append({'track':name,'start_s':float(t[i]),'end_s':float(t[j-1]),'frames':j-i,'slope_st_per_s':slope,'net_change_st':float(z[-1]-z[0])})
            for kind,signal in [('peak',z),('trough',-z)]:
                idx,props=find_peaks(signal,prominence=1,distance=8)
                for m,k in enumerate(idx): all_peaks.append({'track':name,'kind':kind,'time_s':float(t[i+k]),'f0_hz':float(clean[i+k]),'prominence_st':float(props['prominences'][m])})
        def summarize(mask):
            z=clean[mask]; v=z[np.isfinite(z)]; q=np.percentile(v,[10,50,90]) if len(v) else [np.nan]*3
            return {'frames':int(mask.sum()),'raw_voiced_frames':int(np.isfinite(f[mask]).sum()),'qc_flagged_frames':int(flagged[mask].sum()),'qc_voiced_frames':int(len(v)),'p10_hz':q[0],'median_hz':q[1],'p90_hz':q[2],'span_st':float(st(q[2],q[0])),'voiced_frame_ratio':len(v)/max(1,int(mask.sum()))}
        summaries.append({'track':name,'duration_s':duration,'energy_threshold_dbfs':threshold,'vad_speech_s':float(vm.sum()*.03),**summarize(np.ones(len(t),bool))})
        if reviewed is not None:
            for r in reviewed.itertuples():
                approved=str(r.reviewed).lower() in ('true','1','yes'); no_overlap=str(r.overlap).lower() in ('false','0','no');
                if str(r.track)==name and approved and no_overlap and str(r.speaker).lower() not in ('','unknown','overlap'):
                    all_segment_stats.append({'track':name,'start_s':r.start_s,'end_s':r.end_s,'speaker':r.speaker,'transcript':r.transcript,**summarize((t>=float(r.start_s))&(t<float(r.end_s)))})
        for start in np.arange(0,duration,20): all_segment_stats.append({'track':name,'start_s':start,'end_s':min(start+20,duration),'speaker':'unknown','transcript':'',**summarize((t>=start)&(t<start+20))})
    pd.concat(all_frames).to_csv(a.out/'frames.csv',index=False); pd.DataFrame(all_intervals,columns=['track','kind','start_s','end_s','duration_s','speaker','reviewed']).to_csv(a.out/'intervals.csv',index=False); pd.DataFrame(all_peaks,columns=['track','kind','time_s','f0_hz','prominence_st']).to_csv(a.out/'extrema.csv',index=False); pd.DataFrame(summaries).to_csv(a.out/'summary.csv',index=False); pd.DataFrame(all_segment_stats).to_csv(a.out/'window_and_reviewed_summary.csv',index=False)
    pd.DataFrame(all_slopes,columns=['track','start_s','end_s','frames','slope_st_per_s','net_change_st']).to_csv(a.out/'voiced_run_slopes.csv',index=False)
    prov={'source':str(a.audio),'sha256':hashlib.sha256(a.audio.read_bytes()).hexdigest(),'duration_decoded_s':duration,'native_stream':next(s for s in meta['streams'] if s['codec_type']=='audio'),'analysis_rate':sr,'pitch_step_s':step,'rms_window_s':.03,'pitch_primary':[a.floor,a.ceiling],'pitch_sensitivity':[a.alt_floor,a.alt_ceiling],'qc':'flag >3 ST disagreement, voicing disagreement, >9 ST adjacent jump; retain raw; filtered is conservative, not ground truth','vad_mode':a.vad_mode,'vad_frame_s':.03,'speaker_status':'unverified unless manually reviewed manifest; channel not speaker','transcript_status':'not inferred','alignment_status':'not performed','versions':{k:md.version(k) for k in ['numpy','pandas','scipy','soundfile','praat-parselmouth','webrtcvad-wheels']}}
    (a.out/'provenance.json').write_text(json.dumps(prov,indent=2,ensure_ascii=False)); print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__': main()
