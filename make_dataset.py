"""
Generate synthetic geometry problems for probing.

Each problem records:
  prompt          - the question text given to the model
  answer          - the value the question asks for
  prompt_numbers  - the numbers stated in the prompt, in a fixed order (used for baselines)
  targets         - hidden quantities to probe for. Most are NOT written in the prompt,
                    so a probe that recovers them means the model computed them internally.
  target_types    - "reg" (continuous) or "clf" (binary)

Families:
  midpoint       linear control: midpoint coordinates are linear in the stated numbers
  distance       distance between two points (sqrt of a sum of squares)
  triangle_area  area / orientation / perimeter of a triangle from its vertices
  circle_inside  whether a point lies inside a circle (needs a distance, then a comparison)
  rect_diagonal  two-step problem: width + diagonal -> height (never asked) -> area
                 (only ~1000 unique prompts exist with diagonals <= 200)

Usage:
  python make_dataset.py --n_per_family 1500 --out data/geometry.jsonl
"""
import argparse
import json
import math
import random

FINAL = "Put your final answer in \\boxed{}."

LETTERS = ["A", "B", "C", "P", "Q", "R", "M", "N"]


def pick_names(rng, k):
    return rng.sample(LETTERS, k)


def rnd_pt(rng, lo=-20, hi=20):
    return rng.randint(lo, hi), rng.randint(lo, hi)


# ---------------------------------------------------------------- families

def midpoint(rng):
    (x1, y1), (x2, y2) = rnd_pt(rng), rnd_pt(rng)
    a, b = pick_names(rng, 2)
    templates = [
        f"Point {a} is at ({x1}, {y1}) and point {b} is at ({x2}, {y2}). "
        f"What is the x-coordinate of the midpoint of segment {a}{b}? {FINAL}",
        f"In the coordinate plane, {a} = ({x1}, {y1}) and {b} = ({x2}, {y2}). "
        f"Find the x-coordinate of the midpoint of {a}{b}. {FINAL}",
    ]
    t = rng.randrange(len(templates))
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    return dict(
        prompt=templates[t], template=t,
        answer=mx, answer_type="float", asked_target="mid_x",
        prompt_numbers=[x1, y1, x2, y2],
        targets=dict(mid_x=mx, mid_y=my, dx=x2 - x1),
        target_types=dict(mid_x="reg", mid_y="reg", dx="reg"),
    )


def distance(rng):
    (x1, y1), (x2, y2) = rnd_pt(rng), rnd_pt(rng)
    while (x1, y1) == (x2, y2):
        x2, y2 = rnd_pt(rng)
    a, b = pick_names(rng, 2)
    templates = [
        f"Point {a} is at ({x1}, {y1}) and point {b} is at ({x2}, {y2}). "
        f"What is the distance between {a} and {b}? Round to two decimal places. {FINAL}",
        f"Find the length of segment {a}{b}, where {a} = ({x1}, {y1}) and {b} = ({x2}, {y2}). "
        f"Round to two decimal places. {FINAL}",
        f"How far apart are the points ({x1}, {y1}) and ({x2}, {y2})? "
        f"Round to two decimal places. {FINAL}",
    ]
    t = rng.randrange(len(templates))
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    d2 = dx * dx + dy * dy
    d = math.sqrt(d2)
    return dict(
        prompt=templates[t], template=t,
        answer=round(d, 2), answer_type="float", asked_target="dist",
        prompt_numbers=[x1, y1, x2, y2],
        targets=dict(dist=d, dist_sq=d2, abs_dx=dx, abs_dy=dy),
        target_types=dict(dist="reg", dist_sq="reg", abs_dx="reg", abs_dy="reg"),
    )


def triangle_area(rng):
    while True:
        p = [rnd_pt(rng, -15, 15) for _ in range(3)]
        (x1, y1), (x2, y2), (x3, y3) = p
        signed = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(signed) >= 1:
            break
    a, b, c = pick_names(rng, 3)
    templates = [
        f"Triangle {a}{b}{c} has vertices {a} = ({x1}, {y1}), {b} = ({x2}, {y2}), and {c} = ({x3}, {y3}). "
        f"What is the area of the triangle? {FINAL}",
        f"Find the area of the triangle with vertices ({x1}, {y1}), ({x2}, {y2}), and ({x3}, {y3}). {FINAL}",
    ]
    t = rng.randrange(len(templates))
    sides = [math.dist(p[0], p[1]), math.dist(p[1], p[2]), math.dist(p[0], p[2])]
    return dict(
        prompt=templates[t], template=t,
        answer=abs(signed), answer_type="float", asked_target="area",
        prompt_numbers=[x1, y1, x2, y2, x3, y3],
        targets=dict(area=abs(signed), perimeter=sum(sides), longest_side=max(sides),
                     counterclockwise=int(signed > 0)),
        target_types=dict(area="reg", perimeter="reg", longest_side="reg", counterclockwise="clf"),
    )


def circle_inside(rng):
    want_inside = rng.random() < 0.5  # balance yes/no answers
    while True:
        (h, k), (px, py) = rnd_pt(rng, -15, 15), rnd_pt(rng, -15, 15)
        r = rng.randint(2, 15)
        d = math.dist((h, k), (px, py))
        if abs(d - r) > 0.25 and (d < r) == want_inside:  # skip points (almost) on the circle
            break
    templates = [
        f"A circle has center ({h}, {k}) and radius {r}. Is the point ({px}, {py}) inside the circle? "
        f"Answer yes or no. {FINAL}",
        f"Consider the circle centered at ({h}, {k}) with radius {r}. Does the point ({px}, {py}) lie "
        f"strictly inside it? Answer yes or no. {FINAL}",
    ]
    t = rng.randrange(len(templates))
    inside = int(d < r)
    return dict(
        prompt=templates[t], template=t,
        answer="yes" if inside else "no", answer_type="bool", asked_target="inside",
        prompt_numbers=[h, k, r, px, py],
        targets=dict(inside=inside, dist_to_center=d, margin=d - r),
        target_types=dict(inside="clf", dist_to_center="reg", margin="reg"),
    )


def _pythagorean_triples(cmax=200):
    out = set()
    for m in range(2, 40):
        for n in range(1, m):
            if (m - n) % 2 == 1 and math.gcd(m, n) == 1:
                a, b, c = m * m - n * n, 2 * m * n, m * m + n * n
                k = 1
                while k * c <= cmax:
                    out.add((k * a, k * b, k * c))
                    out.add((k * b, k * a, k * c))
                    k += 1
    return sorted(out)


_TRIPLES = _pythagorean_triples()


def rect_diagonal(rng):
    w, h, d = rng.choice(_TRIPLES)
    templates = [
        f"A rectangle has width {w} and a diagonal of length {d}. What is the area of the rectangle? {FINAL}",
        f"The diagonal of a rectangle is {d} and one of its sides is {w}. Find the area of the rectangle. {FINAL}",
        f"A rectangle with a side of length {w} has diagonals of length {d}. Compute its area. {FINAL}",
        f"In rectangle ABCD, AB = {w} and the diagonal AC = {d}. What is the area of ABCD? {FINAL}",
    ]
    t = rng.randrange(len(templates))
    return dict(
        prompt=templates[t], template=t,
        answer=w * h, answer_type="float", asked_target="area",
        prompt_numbers=[w, d],
        targets=dict(height=h, area=w * h, perimeter=2 * (w + h)),
        target_types=dict(height="reg", area="reg", perimeter="reg"),
    )


FAMILIES = dict(midpoint=midpoint, distance=distance, triangle_area=triangle_area,
                circle_inside=circle_inside, rect_diagonal=rect_diagonal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_family", type=int, default=1500)
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/geometry.jsonl")
    args = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = random.Random(args.seed)
    n_total = 0
    with open(args.out, "w") as f:
        for fam in args.families:
            seen, items, tries = set(), [], 0
            # de-duplicate prompts so identical problems can't leak across train/test
            while len(items) < args.n_per_family and tries < 50 * args.n_per_family:
                tries += 1
                ex = FAMILIES[fam](rng)
                if ex["prompt"] in seen:
                    continue
                seen.add(ex["prompt"])
                items.append(ex)
            if len(items) < args.n_per_family:
                print(f"[warn] {fam}: only {len(items)} unique problems available")
            for i, ex in enumerate(items):
                ex = dict(id=f"{fam}-{i:05d}", family=fam, **ex)
                f.write(json.dumps(ex) + "\n")
            n_total += len(items)
            print(f"{fam:14s} {len(items):6d} problems")
    print(f"wrote {n_total} problems to {args.out}")


if __name__ == "__main__":
    main()
