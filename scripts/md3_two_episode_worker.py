"""Internal worker; requires the launcher's inherited experiment ownership."""
import argparse
from pathlib import Path
from src.review.md3_unattended import worker,IDENTITY
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=[IDENTITY],required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--token',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();worker(a.run,a.token,resume=a.resume)
