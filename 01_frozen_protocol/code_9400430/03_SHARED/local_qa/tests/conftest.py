import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'campaign'))
sys.path.insert(0,str(ROOT/'runtime/01_DFL'))
sys.path.insert(0,str(ROOT/'runtime/01_DFL/core'))
