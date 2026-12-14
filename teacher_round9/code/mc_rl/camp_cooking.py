"""Cook and eat with normal recipes; confirm actual inventory changes."""
from mc_rl.features import MEAT_ITEMS

COOKED=tuple(k for k in MEAT_ITEMS if k.startswith('cooked_'))


class CampCooking:
    def __init__(self):
        self.cooked=0;self.eaten=0;self.last=None;self.failed_attempts=0
        self.pending=None

    def observe(self,s,mem):
        if self.last is not None:
            gain=max(0,s['cooked']-self.last['cooked']);self.cooked+=gain
            if self.pending=='smelt_meat':
                self.failed_attempts=0 if gain else self.failed_attempts+1
            if (getattr(mem,'last_macro',None)=='eat' and
                    self.last['hand'] in COOKED and self.last['cooked']>s['cooked']):
                self.eaten+=self.last['cooked']-s['cooked']
        self.last=dict(cooked=s['cooked'],hand=s['hand']);self.pending=None

    def meal(self,s):
        if s['food']>=20 or s['cooked']<1:return None
        return 'equip_meat' if s['hand'] not in COOKED or s.get(s['hand'],0)<1 else 'eat'

    def action(self,c,e,s):
        a=c.route(s,c.home)
        if a:return a
        if s['raw_meat']>=1:
            if self.failed_attempts>=4:
                c.note['cooking_unavailable']='recipe_did_not_produce_cooked_inventory'
                return None
            if not s.get('furnace_near'):
                c.note['cooking_unavailable']='furnace_not_in_range';return None
            if s['coal']+s['log']+s['planks']<1:
                c.note['cooking_unavailable']='no_fuel';return None
            self.pending='smelt_meat';return 'smelt_meat'
        return self.meal(s)

    def info(self):
        return dict(cooked_confirmed=self.cooked,eaten_cooked_confirmed=self.eaten,
                    recipe_failures=self.failed_attempts)
