#!/usr/bin/env python3
import argparse
from pathlib import Path
from baselines import source_check
p=argparse.ArgumentParser()
p.add_argument('--repo',required=True)
a=p.parse_args()
print(source_check(Path(a.repo).expanduser().resolve())['commit'])
print('SOURCE_CHECK_OK')
