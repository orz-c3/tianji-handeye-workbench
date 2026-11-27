"""Full-board experiment copy. Shared camera and solver modules come from the workbench."""
from pathlib import Path

import handeye as workbench

__path__.append(str(Path(workbench.__file__).parent))
