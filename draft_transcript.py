"""Optional WhisperX adapter; automatic segments are drafts, not approved sentences."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('audio'); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cpu'); p.add_argument('--model',default='small.en'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    import whisperx
    audio=whisperx.load_audio(a.audio)
    m=whisperx.load_model(a.model,a.device,compute_type='int8' if a.device=='cpu' else 'float16',language='en'); result=m.transcribe(audio,batch_size=4)
    align,meta=whisperx.load_align_model(language_code=result['language'],device=a.device)
    res=whisperx.align(result['segments'],align,meta,audio,a.device,return_char_alignments=False)
    (a.out/'whisperx_raw.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
    draft=[dict(start=s['start'],end=s['end'],text=s['text'],text_verified=False,speaker_verified=False,overlap=None) for s in res['segments']]
    (a.out/'manifest_draft.json').write_text(json.dumps(draft,ensure_ascii=False,indent=2)); print('Review transcript, sentence boundaries, speaker and overlap before scoring.')
if __name__=='__main__':main()
