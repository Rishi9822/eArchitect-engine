import json, math, os
t = json.load(open("inputs/hexagon.json"))
shapes = {
 "rect_20x15":  [(0,0),(20,0),(20,15),(0,15)],
 "pentagon":    [(0,0),(22,0),(26,10),(12,18),(0,12)],
 "concave_L":   [(0,0),(24,0),(24,9),(11,9),(11,18),(0,18)],
 "trapezoid":   [(0,0),(24,0),(18,16),(4,16)],
 "acute_wedge": [(0,0),(26,0),(26,5),(9,16),(0,12)],
}
def rot(pts, deg):
    cx=sum(p[0] for p in pts)/len(pts); cy=sum(p[1] for p in pts)/len(pts); a=math.radians(deg)
    return [(cx+(x-cx)*math.cos(a)-(y-cy)*math.sin(a), cy+(x-cx)*math.sin(a)+(y-cy)*math.cos(a)) for x,y in pts]
shapes["rect_rot17"] = rot(shapes["rect_20x15"], 17)
os.makedirs("inputs", exist_ok=True)
for name, pts in shapes.items():
    d = json.loads(json.dumps(t))
    d["plot"]["points"] = [{"x": round(x,4), "y": round(y,4)} for x,y in pts]
    json.dump(d, open(f"inputs/{name}.json","w"), indent=2)
