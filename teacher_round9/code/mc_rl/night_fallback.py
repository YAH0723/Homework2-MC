"""Night-only, persistent three-block pit shelter using existing course actions."""


class NightFallback:
    def __init__(self):
        self.closed=False
        self.started=None

    def action(self,c,e,s,p,tracker):
        if self.started is None:
            self.started=s['ticks']
            e._end_encounter()
            e.shaft_anchor=None;e.pit=None;e.bad_shaft=None;e.committed=False
            c.route_waypoint=None;c.route_destination=None
        # Reuse the course teacher's checked floor, shaft walls and real roof
        # placement feedback. Keep this state across frames instead of resuming ore.
        action=e._day_shelter(s,p,tracker,'night_without_coal_emergency_pit')
        self.closed=bool(e.pit and e.pit.get('roof') and s['sealed']>0)
        c.note['emergency']=dict(start_tick=self.started,anchor=e.shaft_anchor,
                depth=e.shaft_depth(s),closed=self.closed,reason=e.day_reason)
        c.closed=self.closed
        return c.emit(e,action,'emergency_'+str(e.day_reason))
