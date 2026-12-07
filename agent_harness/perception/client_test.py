"""Small test client: python client_test.py IMAGE [--url http://127.0.0.1:18800]
Runs the fixed bench prompts, prints latency and writes overlay JPEGs to --out."""
import argparse, base64, io, json, os, time, urllib.request
from PIL import Image, ImageDraw

SAM_PROMPTS = ["beaker", "glass bottle", "dropper", "glass rod", "test tube rack"]
MOLMO_PROMPTS = ["Point to the mouth of the glass bottle", "Point to the rim of the beaker"]
COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0)]


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--url", default="http://127.0.0.1:18800")
    ap.add_argument("--out", default="out"); ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=None, help="SAM3 text score threshold (service default 0.5)")
    ap.add_argument("--prompts", nargs="*", help="override the SAM3 text prompts")
    ap.add_argument("--only", choices=["sam3", "molmo"])
    ap.add_argument("--points", action="store_true", help="also run /sam3/points seeded from the first Molmo point")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = Image.open(a.image).convert("RGB")
    buf = io.BytesIO(); img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    stem = os.path.splitext(os.path.basename(a.image))[0]
    print("health:", json.dumps(json.load(urllib.request.urlopen(a.url + "/health"))))
    if a.only != "molmo":
        for p in (a.prompts or SAM_PROMPTS):
            for _ in range(a.repeat):
                res, dt = post(a.url, "/sam3/text", {"image_png_b64": b64, "prompt": p, **({"threshold": a.threshold} if a.threshold is not None else {})})
            ov = img.convert("RGBA")
            for i, m in enumerate(res["masks"]):
                mk = Image.open(io.BytesIO(base64.b64decode(m["png_b64"]))).convert("L")
                col = Image.new("RGBA", img.size, COLORS[i % 4] + (0,))
                col.putalpha(mk.point(lambda v: 110 if v > 127 else 0))
                ov = Image.alpha_composite(ov, col)
                ImageDraw.Draw(ov).rectangle(m["box"], outline=COLORS[i % 4], width=3)
            print(f"sam3 '{p}': {len(res['masks'])} masks {[(m['box'], m['score']) for m in res['masks']]} {dt:.2f}s")
            ov.convert("RGB").save(f"{a.out}/{stem}_sam3_{p.replace(' ', '_')}{'_t%g' % a.threshold if a.threshold is not None else ''}.jpg", quality=80)
    if a.only != "sam3":
        for p in MOLMO_PROMPTS:
            for _ in range(a.repeat):
                res, dt = post(a.url, "/molmo/point", {"image_png_b64": b64, "prompt": p})
            ov = img.copy(); d = ImageDraw.Draw(ov)
            for u, v in res["points"]:
                d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(255, 0, 0), width=4)
                d.line([u - 16, v, u + 16, v], fill=(255, 0, 0), width=2)
                d.line([u, v - 16, u, v + 16], fill=(255, 0, 0), width=2)
            print(f"molmo '{p}': {res['points']} raw={res['raw_text']!r} {dt:.2f}s")
            ov.save(f"{a.out}/{stem}_molmo_{p.split(' the ')[-1].replace(' ', '_').replace('of_','')}.jpg", quality=80)
            if a.points and res["points"] and p == MOLMO_PROMPTS[0]:
                # point-prompted SAM3 seeded from the first Molmo point
                pt = res["points"][0]
                for _ in range(a.repeat):
                    mres, dt = post(a.url, "/sam3/points", {"image_png_b64": b64, "points": [pt], "labels": [1]})
                ov2 = img.convert("RGBA")
                for m in mres["masks"][:1]:
                    mk = Image.open(io.BytesIO(base64.b64decode(m["png_b64"]))).convert("L")
                    col = Image.new("RGBA", img.size, (255, 0, 0, 0))
                    col.putalpha(mk.point(lambda v: 110 if v > 127 else 0))
                    ov2 = Image.alpha_composite(ov2, col)
                    ImageDraw.Draw(ov2).rectangle(m["box"], outline=(255, 0, 0), width=3)
                ImageDraw.Draw(ov2).ellipse([pt[0]-9, pt[1]-9, pt[0]+9, pt[1]+9], outline=(0, 255, 0), width=4)
                print(f"sam3 points seeded {pt}: {[(m['box'], m['score']) for m in mres['masks']]} {dt:.2f}s")
                ov2.convert("RGB").save(f"{a.out}/{stem}_sam3points_from_molmo.jpg", quality=80)


if __name__ == "__main__":
    main()
