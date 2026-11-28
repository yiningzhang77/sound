import tempfile, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
with tempfile.TemporaryDirectory() as td:
    p=Path(td); sr=16000; t=np.arange(sr*2)/sr
    # Known harmonic-rich 180/240 Hz with 1 second silence, distinct per channel.
    tone=lambda f: .12*np.sin(2*np.pi*f*t)+.06*np.sin(4*np.pi*f*t)+.03*np.sin(6*np.pi*f*t)
    x=np.column_stack([np.r_[tone(180),np.zeros(sr),tone(180)],np.r_[tone(240),np.zeros(sr),tone(240)]])
    sf.write(p/'fixture.wav',x,sr,subtype='FLOAT')
    subprocess.run([sys.executable,str(Path(__file__).with_name('acoustic_engine.py')),str(p/'fixture.wav'),'--out',str(p/'out')],check=True)
    d=pd.read_csv(p/'out'/'frames.csv'); s=pd.read_csv(p/'out'/'summary.csv')
    assert abs(s.iloc[0].median_hz-180)<2 and abs(s.iloc[1].median_hz-240)<2
    assert d.loc[(d.time_s>2.15)&(d.time_s<2.85),'f0_raw_hz'].isna().all()
    assert set(d.track)=={'ch0','ch1'}
    print('PASS: known F0 ±2 Hz, unvoiced interior stays missing, separate tracks; synthetic fixture only.')
