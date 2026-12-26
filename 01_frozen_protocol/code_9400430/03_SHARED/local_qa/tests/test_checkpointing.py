import sys,hashlib,json,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"runtime/01_DFL"))
from checkpointing import save_checkpoint,load_checkpoint,CheckpointMismatch,canonical_hash
from forecasting.model import CarbonLSTM
def test_checkpoint_roundtrip_and_mismatch(tmp_path):
    m=CarbonLSTM(1,4,12,3);meta={"method_id":"ENGINEERING","config_hash":"a"*64,"seed":42,"dataset_hash":"b"*64}
    p=tmp_path/"c.pt";save_checkpoint(p,m,meta)
    c=CarbonLSTM(1,4,12,3);load_checkpoint(p,c,meta)
    assert all(torch.equal(a,b) for a,b in zip(m.parameters(),c.parameters()))
    bad=dict(meta);bad["seed"]=43
    import pytest
    with pytest.raises(CheckpointMismatch):load_checkpoint(p,c,bad)
