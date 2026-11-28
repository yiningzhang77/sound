"""Legacy PocketSphinx 5prealpha C ABI (Debian libpocketsphinx.so.3).
Word and unconstrained phone hypotheses only; NOT calibrated pronunciation scores.
"""
import ctypes as C
import ctypes.util
from pathlib import Path
import numpy as np
P=C.c_void_p; I=C.c_int; S=C.c_char_p
ROOT=Path('/usr/share/pocketsphinx/model/en-us')
def decode(pcm,mode='word',root=ROOT):
    lib=C.CDLL('libpocketsphinx.so.3'); base=C.CDLL('libsphinxbase.so.3')
    def bind(l,n,rest,args):
        f=getattr(l,n); f.restype=rest; f.argtypes=args; return f
    args=bind(lib,'ps_args',P,[])()
    parse=bind(base,'cmd_ln_parse_r',P,[P,P,I,C.POINTER(S),I]); free_config=bind(base,'cmd_ln_free_r',I,[P]); init=bind(lib,'ps_init',P,[P]); free=bind(lib,'ps_free',I,[P]); start=bind(lib,'ps_start_utt',I,[P]); end=bind(lib,'ps_end_utt',I,[P]); process=bind(lib,'ps_process_raw',I,[P,C.POINTER(C.c_int16),C.c_size_t,I,I]); seg=bind(lib,'ps_seg_iter',P,[P]); nxt=bind(lib,'ps_seg_next',P,[P]); word=bind(lib,'ps_seg_word',S,[P]); frames=bind(lib,'ps_seg_frames',None,[P,C.POINTER(I),C.POINTER(I)]); prob=bind(lib,'ps_seg_prob',I,[P,C.POINTER(I),C.POINTER(I),C.POINTER(I)])
    opts=['sound','-hmm',str(root/'en-us'),'-dict',str(root/'cmudict-en-us.dict'),'-samprate','16000','-frate','100','-logfn','/dev/null']
    opts+=['-allphone',str(root/'en-us-phone.lm.bin'),'-allphone_ci','yes','-lw','2.0','-beam','1e-20','-pbeam','1e-20'] if mode=='phone' else ['-lm',str(root/'en-us.lm.bin')]
    arr=(S*len(opts))(*[v.encode() for v in opts]); cfg=parse(None,args,len(opts),arr,1)
    if not cfg: raise RuntimeError('config failed')
    dec=init(cfg)
    if not dec: free_config(cfg); raise RuntimeError('decoder init failed')
    try:
        pcm=np.ascontiguousarray(np.clip(pcm,-1,1-1/32768)*32768,dtype=np.int16)
        if start(dec)<0 or process(dec,pcm.ctypes.data_as(C.POINTER(C.c_int16)),len(pcm),0,1)<0 or end(dec)<0: raise RuntimeError('decoding failed')
        it=seg(dec); result=[]
        while it:
            a=I(); b=I(); ac=I(); lm=I(); lb=I(); frames(it,C.byref(a),C.byref(b)); raw=prob(it,C.byref(ac),C.byref(lm),C.byref(lb)); token=word(it).decode()
            if token not in ('<s>','</s>','<sil>','[NOISE]','[SPEECH]','SIL'):
                result.append({'token':token,'start':a.value/100,'end':min(len(pcm)/16000,(b.value+1)/100),'decoder_logprob':raw})
            it=nxt(it)
        return result
    finally: free(dec); free_config(cfg)

def dictionary(root=ROOT):
    d={}
    for l in (root/'cmudict-en-us.dict').read_text().splitlines():
        fields=l.split()
        if len(fields)>1: d.setdefault(fields[0].split('(')[0].lower(),[]).append(fields[1:])
    return d
