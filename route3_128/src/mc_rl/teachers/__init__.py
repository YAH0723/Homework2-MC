"""One teacher per task. Only the active instance is retained for an episode."""
from .explore import ExploreTeacher
from .wood import WoodTeacher
from .craft import CraftTeacher
from .tools import ToolsTeacher
from .hunt import HuntTeacher
from .eat import EatTeacher
from .shelter import ShelterTeacher
from .torch import TorchTeacher
from .nightfall import NightfallTeacher
from .survive_day import SurviveDayTeacher

TEACHERS = {
    'explore': ExploreTeacher, 'wood': WoodTeacher,
    'craft': CraftTeacher, 'tools': ToolsTeacher,
    'hunt': HuntTeacher, 'eat': EatTeacher,
    'shelter': ShelterTeacher, 'torch': TorchTeacher,
    'nightfall': NightfallTeacher, 'survive_day': SurviveDayTeacher,
}
