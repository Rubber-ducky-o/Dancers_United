#WILL SAVE LOCALLY TEMPORARILY#
from pathlib import Path
import OpenCV
direct = Path('')

if direct.is_dir():
    pass
else:
    try:
        direct.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f'Could not save video at {direct}')