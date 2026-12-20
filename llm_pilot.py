"""Compatibility entry point: run the integrated pipeline evaluation."""
import argparse
from run_eval import run_all
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--live',action='store_true'); p.add_argument('--max-calls',type=int,default=50); a=p.parse_args()
    if not a.live or a.max_calls<1: p.error('Use --live and a positive --max-calls to authorize paid inference')
    run_all(True,a.max_calls)
