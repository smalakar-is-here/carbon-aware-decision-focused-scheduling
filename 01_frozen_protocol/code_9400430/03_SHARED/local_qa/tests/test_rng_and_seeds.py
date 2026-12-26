import json
from pathlib import Path
from rng_mapping import substream_seed
ROOT=Path(__file__).resolve().parents[2]
def test_rng_replay_and_cross_rq_separation():
    assert substream_seed("RQ1",42,"model_init")==substream_seed("RQ1",42,"model_init")
    assert substream_seed("RQ1",42,"model_init")!=substream_seed("RQ2",42,"model_init")
    assert substream_seed("RQ1",42,"model_init")!=substream_seed("RQ1",42,"scheduler_search")
def test_seed_manifests():
    d=ROOT/"campaign/FINAL_RQ1_RQ2_SEED_MANIFESTS"
    for rq in ("RQ1","RQ2"):
        x=json.loads((d/f"{rq}_REPLICATION_SEEDS.json").read_text())
        assert x["replication_seeds"]==list(range(42,72))
        assert x["cross_rq_run_reuse"] is False
