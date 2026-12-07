"""Launch only the explicitly authorized corrected two-episode review."""
import argparse,json
from pathlib import Path
from src.review.md3_unattended import launch,IDENTITY,BASE
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--launch',choices=[IDENTITY],required=True)
    p.add_argument('--run',type=Path,default=BASE/'unattended_run_001')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();print(json.dumps(launch(a.run,resume=a.resume),indent=2))
