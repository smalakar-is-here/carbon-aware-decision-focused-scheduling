from __future__ import annotations
import hashlib
def substream_seed(rq, replication_seed, label):
    if rq not in {"RQ1","RQ2"}: raise ValueError("bad rq")
    if replication_seed not in range(42,72): raise ValueError("bad frozen seed")
    msg=f"CarbonLGMH|RQ1_RQ2_CONFIRMATORY|{rq}|{replication_seed}|{label}".encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:8],"big")
