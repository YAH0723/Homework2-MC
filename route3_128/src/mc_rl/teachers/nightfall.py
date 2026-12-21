from .survive_day import SurviveDayTeacher


class NightfallTeacher(SurviveDayTeacher):
    """Use the same decisions from spawn until the nightfall task ends.

    TaskEnv owns its distinct task vector, milestones and 16000-tick horizon.
    No separate crafting priorities, sensing rules or early shelter clock.
    """
