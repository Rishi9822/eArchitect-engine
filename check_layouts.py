import json, sys, math, glob, itertools
from collections import defaultdict, deque, Counter
from shapely.geometry import Polygon
from shapely.ops import polylabel, unary_union

FORBIDDEN = {frozenset(p) for p in [("toilet","toilet"),("toilet","kitchen"),("toilet","dining"),
  ("bedroom","bedroom"),("bedroom","kitchen"),("parking","toilet"),("parking","bedroom")]}
ENTRANCE_OK = {"living","foyer","corridor","dining"}
CAP_SQM = {"toilet":6,"kitchen":14,"dining":16,"bedroom":20,"living":30}
WARN = {"OVERSIZED","ACUTE_HABITABLE","CORRIDOR_NARROW","CARPET_SUM_MISMATCH"}
rt = lambda rid: rid.rsplit("_",1)[0]
P = lambda pts: Polygon([(q["x"],q["y"]) for q in pts])

def angles(p):
    pts = list(p.exterior.coords)[:-1]
    if not p.exterior.is_ccw: pts = pts[::-1]
    out = []
    for i in range(len(pts)):
        a,b,c = pts[i-1], pts[i], pts[(i+1)%len(pts)]
        v1=(a[0]-b[0],a[1]-b[1]); v2=(c[0]-b[0],c[1]-b[1])
        if math.hypot(*v1)<1e-9 or math.hypot(*v2)<1e-9: out.append(0.0); continue
        ang=math.degrees(abs(math.atan2(v1[0]*v2[1]-v1[1]*v2[0], v1[0]*v2[0]+v1[1]*v2[1])))
        if abs(ang-180)<0.5: continue
        if (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]) < 0: ang = 360-ang
        out.append(ang)
    return out

def check(c, data):
    E=[]; add=lambda code,msg: E.append((code,msg))
    rooms={r["id"]:r for r in c["rooms"]}; corr={k["id"]:k for k in c.get("corridors",[])}
    walls={w["id"]:w for w in c["walls"]}; doors=c["doors"]; ents=c.get("entrances",[]); wins=c.get("windows",[])
    polys={}
    for rid,r in rooms.items():
        p=P(r["polygon"]); polys[rid]=p
        if not p.is_valid: add("INVALID_POLYGON",rid)
        a=angles(p)
        if a:
            m=min(a)
            if m<20: add("SPIKE_OR_SLIVER",f"{rid} min angle {m:.1f}")
            elif m<60 and rt(rid) in ("bedroom","living","dining","kitchen"): add("ACUTE_HABITABLE",f"{rid} {m:.1f}")
        cap=CAP_SQM.get(rt(rid))
        if cap and p.area>cap: add("OVERSIZED",f"{rid} {p.area:.1f} m2 > {cap}")
    parts=[p.area for p in polys.values()]+[P(k["polygon"]).area for k in corr.values()]+[d["area_sqm"] for d in c.get("dead_spaces",[])]
    bld=data["buildable_area"]["area_sqm"]
    if abs(sum(parts)-bld)>0.05: add("AREA_NOT_CLOSED",f"parts={sum(parts):.3f} buildable={bld:.3f}")
    try:
        if unary_union(list(polys.values())).area < sum(p.area for p in polys.values())-0.05: add("ROOM_OVERLAP","rooms overlap")
    except Exception:
        add("ROOM_OVERLAP","rooms overlap (invalid geometry union)")
    cs=sum(r.get("carpet_area_sqm",0) for r in rooms.values())
    if abs(cs-c["measurements"]["carpet_area_sqm"])>0.05: add("CARPET_SUM_MISMATCH",f"{cs:.3f} vs {c['measurements']['carpet_area_sqm']}")
    ext=sum(w["length"] for w in walls.values() if w["type"]=="exterior")
    if abs(ext-c["measurements"]["perimeter_m"])>0.01: add("EXT_WALLS_NOT_PERIMETER",f"{ext:.3f} vs {c['measurements']['perimeter_m']}")
    byw=defaultdict(list)
    def opening(kind,o):
        w=walls.get(o["wall_id"])
        if not w: add("OPENING_NO_WALL",f"{kind} {o['id']}"); return
        dx=w["end"]["x"]-w["start"]["x"]; dy=w["end"]["y"]-w["start"]["y"]; L=math.hypot(dx,dy)
        rx=o["position"]["x"]-w["start"]["x"]; ry=o["position"]["y"]-w["start"]["y"]
        t=(rx*dx+ry*dy)/L; h=o["width"]/2
        if abs(rx*dy-ry*dx)/L>0.05: add("OPENING_OFF_WALL",f"{kind} {o['id']}")
        if t-h<-0.01 or t+h>L+0.01: add("OPENING_EXCEEDS_WALL",f"{kind} {o['id']} on {o['wall_id']}")
        byw[o["wall_id"]].append((kind,o["id"],t-h,t+h))
    for d in doors: opening("door",d)
    for e in ents: opening("entrance",e)
    for w in wins: opening("window",w)
    for wid,l in byw.items():
        for a,b in itertools.combinations(l,2):
            ov=min(a[3],b[3])-max(a[2],b[2])
            if ov>0.05: add("OPENING_OVERLAP",f"{wid}: {a[0]} {a[1]} x {b[0]} {b[1]} by {ov:.2f} m")
    adj=defaultdict(set)
    for d in doors:
        a,b=d["from_room"],d["to_room"]
        if a and b:
            adj[a].add(b); adj[b].add(a)
            if frozenset((rt(a),rt(b))) in FORBIDDEN: add("FORBIDDEN_DOOR",f"{d['id']} {a}<->{b}")
    def reach(s, stop=lambda n: False):
        seen={s}; q=deque([s])
        while q:
            n=q.popleft()
            if n!=s and stop(n): continue
            for m in adj[n]:
                if m not in seen: seen.add(m); q.append(m)
        return seen
    if len(ents)!=1: add("ENTRANCE_COUNT",str(len(ents)))
    else:
        er=ents[0]["room_id"]
        if rt(er) not in ENTRANCE_OK: add("ENTRANCE_ROOM",er)
        nodes={n for n in set(rooms)|set(corr) if rt(n)!="parking"}
        miss=nodes-reach(er)
        if miss: add("UNREACHABLE",", ".join(sorted(miss)))
        toilets=[r for r in rooms if rt(r)=="toilet"]; stopbed=lambda n: rt(n)=="bedroom"
        pub=reach(er,stopbed)
        if toilets and not any(t in pub for t in toilets): add("NO_GUEST_TOILET","no toilet reachable without crossing a bedroom")
        for b in [r for r in rooms if rt(r)=="bedroom"]:
            if not any(t in reach(b,stopbed) for t in toilets): add("BEDROOM_NO_TOILET",b)
    wa=defaultdict(float)
    for w in wins:
        if w["type"]!="ventilation": wa[w["room_id"]]+=w["area_sqm"]
    for rid,p in polys.items():
        if rt(rid) in ("bedroom","living","dining") and wa[rid]<0.10*p.area-1e-6:
            add("LIGHT_BELOW_10PCT",f"{rid} {wa[rid]:.2f} < {0.1*p.area:.2f}")
        if rt(rid)=="toilet" and not any(w["room_id"]==rid for w in wins) and not rooms[rid].get("mechanical_ventilation"):
            add("TOILET_NO_VENT",rid)
    if "corridor" in c["strategy"] and not corr: add("CORRIDOR_STRATEGY_EMPTY",c["strategy"])
    for k,v in corr.items():
        p=P(v["polygon"]); d=2*polylabel(p,0.01).distance(p.exterior)
        if d<1.0: add("CORRIDOR_NARROW",f"{k} inscribed {d:.2f} m")
    n=len(rooms); k=len(doors)+len(ents)
    if not (n+1<=k<=n+4): add("DOOR_COUNT",f"{k} openings for {n} rooms")
    return E

def compare(fa,fb):
    a=json.load(open(fa))["candidates"][0]; b=json.load(open(fb))["candidates"][0]
    ra=sorted(r["area_sqm"] for r in a["rooms"]); rb=sorted(r["area_sqm"] for r in b["rooms"])
    ok = abs(a["score"]["overall"]-b["score"]["overall"])<=0.01 and len(a["doors"])==len(b["doors"]) \
         and len(ra)==len(rb) and all(abs(x-y)<=0.1 for x,y in zip(ra,rb))
    print(f"ROTATION TEST {'PASS' if ok else 'FAIL'}: overall {a['score']['overall']} vs {b['score']['overall']}, doors {len(a['doors'])} vs {len(b['doors'])}")
    return ok

if __name__=="__main__":
    args=sys.argv[1:]
    if args and args[0]=="--compare": sys.exit(0 if compare(args[1],args[2]) else 1)
    show_rej="--rejected" in args
    files=[f for a in args if not a.startswith("--") for f in glob.glob(a)]
    bad=False
    for f in files:
        data=json.load(open(f)); cands=data.get("candidates",[]); rej=data.get("rejected_candidates",[])
        print(f"\n=== {f} | returned={len(cands)} rejected={len(rej)} | reasons={dict(Counter(r.get('rejection_reason') for r in rej))}")
        if not cands: print("  FAIL: no valid candidate returned"); bad=True
        for c in cands:
            E=check(c,data); hard=[e for e in E if e[0] not in WARN]
            says=c.get("validation",{}).get("valid")
            print(f"  [{c['id'][-4:]}] {c['strategy']} overall={c['score']['overall']} engine_valid={says} hard={len(hard)} warn={len(E)-len(hard)}")
            for code,msg in E: print(f"      {'ERR ' if code not in WARN else 'warn'} {code}: {msg}")
            if hard: bad=True
            if says and hard: print("      >>> ENGINE SAID VALID BUT CHECKER FOUND HARD ERRORS")
        if show_rej:
            for c in rej: print(f"  (rejected {c['id'][-4:]}) {c.get('rejection_reason')}")
    print("\nOVERALL:", "FAIL" if bad else "PASS"); sys.exit(1 if bad else 0)
