from mc_rl.features import HORIZONTAL_MOVES
def cycling(day):
    """Lower bound on exact movement loops, regardless of per-action displacement."""
    def signature(r):
        b = r["before"]
        return (r["executed"], round(b["x"],1), round(b["z"],1), round(b["y"],1),
                round(b["yaw"] % 360), round(b["pitch"]), b["meat"], b["log"], b["coal"])
    seq = list(map(signature,day))
    best = dict(n=0,ticks=0,period=0,rows=[])
    for p in range(2,17):
        hits=0
        for i in range(p,len(day)):
            hits = hits+1 if seq[i] == seq[i-p] else 0
            if hits < 2*p or hits+p <= best["n"]:
                continue
            start = i-hits-p+1
            if not any(k[0] in HORIZONTAL_MOVES for k in seq[start:start+p]):
                continue
            best = dict(n=hits+p, period=p, rows=[start,i],
                        ticks=int(day[i]["after"]["ticks"]-day[start]["before"]["ticks"]))
    return best


