"""服务端测试需要仓库根在 sys.path 上（``server`` 是顶层包）。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
