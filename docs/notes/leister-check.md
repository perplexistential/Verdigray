# Does our copperplate engraving match Leister's paper?

> **Status: fixed** (2026-12-01). Deviations 2-5 in the table below are fixed in `Scene::calcHatching`:
> - The ring term r is off unless `ring a0 c0 d0` is given. `legacy_rings` restores the old always-on rings.
> - The sawtooth is continuous for f < 0.
> - The union follows Eq.4.
> - The tone and r·d0 terms are added once.
>
> `hatch_set::read` and `lamina::read` now warn on unknown tokens and give the scene line.
> Before/after image: `docs/notes/leister-fix-side-by-side.png`.
> - The `*_leister` scenes are unchanged.
> - desert_1_1000px loses the wide ring bands and the doubled tone: its sphere and pyramid go from heavy black banding to a lighter, even two-lamina triangle/dot texture.
> - `scenes/leister_crosshatch.ray` shows the Fig. 2(4) cross-hatch, which now works.
>
> The parameter docs are in the README, under "Copperplate parameters". The text below is the original check, kept as written.

Source: Wolfgang Leister, "Computer Generated Copper Plates", Computer Graphics Forum 13(1), March 1994, pp. 69-77.
[The paper at its publisher](https://doi.org/10.1111/1467-8659.1310069). The copy read here is a 2007 printout of Leister's 1997 web reprint (nr.no), 9 pages; it is not in this repository.
Page numbers below are pages of that printout. Two limits of this copy:
- It omits the appendix with the VERA syntax and parameter values (p.9 note).
- Its Figure 2 images are substitutes for the originals (p.7-8 note).

So **the paper never states numeric parameter values**. The values recommended below come from the formulas and Figure 2.

Comparison image: `docs/notes/leister-check-side-by-side.png`. It has three columns:
1. current parameters;
2. current parameters with the code's depth-ring term switched off;
3. recommended parameters.

Column 1→2 shows what the code deviation does. Column 2→3 shows what the parameters do.

## Verdict

**Mostly right.** The structure is Leister's:
- a ray-traced hit point;
- planar laminae giving a sawtooth b_i (Eq.3);
- weighted sum (Eq.5) plus the brightness term (h−hb)·hf;
- a black/white threshold.

There are **four code deviations from the formula**. Only one of them, the always-on depth-ring term r, changes these renders.

**Why "it looks a little wild": mostly the scene parameters, not the code.** Column 2 of the image shows it. With the code's r-term neutralised, the spheres keep their fat bands and concentric ovals, and the ass4 floor turns almost solid black. In detail:
- The line spacing is far too coarse: 4-5 lines across a sphere, where Leister's Fig. 2 has about 15-20.
- Several plane normals point at the camera, which makes concentric ovals.
- c=d=1 adds each lamina twice. Two laminae with c=d=1 produces the triangle pattern Leister warns about (p.4).
- hb/hf are set so most of every object is 70-95% ink.
- In desert_1 both hatched objects are back-lit, and one is black. Their h is constant (measured 0.039 and 0.000), so the tone term carries no shading at all.

The code's r-term adds the sawtooth "triangle" texture on the desert pyramid, and the extra banding and chevrons on the ass4 floor.

## Paper formula vs our code (`src/scene.cc` `Scene::calcHatching`, ~l.800-885)

| # | Paper (PDF page, Eq.) | Our code | Verdict |
|---|---|---|---|
| 1 | Hit point **t = p + λ·r** (p.3, Eq.1) | `t = ray.get_p()` (set at the hit by `set_p(T)`) | Same. |
| 2 | **r = (λ mod a0)/a0** (p.4, Eq.2). It is a separate, optional "first possibility": a0, c0, d0 are its own material parameters. Leister says it gives "an interference pattern with a circular structure" and few variations. | `l = fmod(T, a0)/a0`, but a0, c0, d0 are **lamina 0's a, c, d**. So r is always on, its ring spacing equals lamina 0's spacing parameter, and it cannot be switched off independently. | **Bug (deviation).** Concentric depth rings around the eye are mixed into every hatch: `max(b,r)` and `+r·d0`. |
| 3 | **b_i = (f_i mod a_i)/a_i** if f_i ≥ 0, **(a_i − f_i mod a_i)/a_i** if f_i < 0, with f_i = e_i·(t,1) (p.4, Eq.3). This is a continuous sawtooth in [0,1). | f<0: `b = a - fmod(f,a)/a`. The parenthesis is misplaced and C `fmod` of a negative number is negative, so b ∈ [a, a+1) with the slope reversed. Probe: a=1, f=−0.1 → code 1.1, paper 0.9. | **Bug.** Lines vanish or shift on the f<0 side of the first plane. It is latent in every scene because the readme's "use a large e4" keeps f ≥ 0, which is exactly why that advice exists. |
| 4 | **x1 ∪ x2 = max(x1,x2)** if x2 ≥ 0, **min(x1, −x2)** if x2 < 0 (p.5, Eq.4) | `min(x1, 1 − x2)` (both the inner and outer union) | **Bug.** It breaks the negative-c "inverse lines" trick of Fig. 2(4) (p.7): with c2 = −1 the second lamina has no effect. Not active in current scenes: the only `c -1.0` sits in a lamina disabled by `#begin_lamina`. |
| 5 | **κ = ∪_i c_i·b_i ∪ r·c0 + Σ_i d_i·b_i + r·d0 + (h−hb)·hf** (p.5, Eq.5). r·d0 and (h−hb)·hf are added **once**. | `theSum += d·b + thickness + r·d0` **inside the per-lamina loop** | **Bug.** With 2 laminae the brightness term and r·d0 are counted twice. This affects desert_1_1000px (2 active laminae on the sphere and pyramid). |
| 6 | Threshold κ to black/white in post (p.3-4, p.6). No threshold value given. | `κ ≥ 0.5` → white, else `edge_color`, per sample, then AA averaging | Deliberate. AA gives grey line edges, which Leister allows (p.6). |
| 7 | h = "weighted sum of the RGB value" (p.5) | mean of the final RGB (after reflection/refraction) | Deliberate, equivalent. |
| 8 | Second-order rays combine κ with Eq.6 (p.6) | Not implemented. Mirrors and glass pass on *colour*. A hatched object seen in a mirror still returns its thresholded b/w, so it looks similar. | Deliberate simplification. |
| 9 | Up to three laminae (p.7) | Up to two (`numOfLamina() < 2`) | Deliberate (readme). |
| 10 | Edges by image-space detection on λ, cos, ids (p.5-6) | Geometric silhouette test (`calcEdge`, `edge_width`) | Deliberate, different method. |
| 11 | Plane coefficients are raw (p.4) | Raw. Line spacing in world units is **a / ‖(e1,e2,e3)‖**, not a. | Same as the paper, but it makes `a` misleading: (5,7,5) with a=0.4 means 0.04 world units. |

Parser gotcha found on the way: `hatch_set::read` silently ignores unknown tokens. `#begin_lamina` (no space after `#`) therefore disables the header, and the following a/e/c/d lines are silently dropped. That is why the ass4 red sphere and the desert_1 pyramid have **one** lamina even though the files look like they have two.

## How the parameters map to line weight (derived from Eq.5 and the code)

For one lamina with r off, the ink fraction (line width as a share of the line period) is:

    ink(h) = clamp( (0.5 + hf·(hb − h)) / (c + d) , 0, 1 )

The current default of c=d=1, hb=1, hf=1 gives ink = (1.5 − h)/2:
- 25% ink even at h = 1, so highlights never come out clean;
- about 70% ink at the h ≈ 0.1 these dark objects have.

Leister's Fig. 2 (1b) (p.7) goes from heavy lines in shadow to white at the glossy spot.

## Recommended parameters

The recipe, used in `scenes/ass4_refract_leister.ray` and `scenes/desert_1_leister.ray`:
1. **One lamina per object, c=0, d=1** (a plain Eq.5 sum).
   - Two laminae summed give Leister's triangle pattern (p.4).
   - Two laminae combined with ∪ give dots: Fig. 2(3a). Cross-hatching needs negative c, which is broken by bug 4.
2. **Line spacing s ≈ object diameter / 15** (Fig. 2 has about 15-20 lines per sphere). Keep it **at least 4-5 px per period** at the render resolution, or it aliases (p.6-7). This is a world spacing of 0.1 for ass4 at 500 px and 0.2 for desert_1 at 300 px. For desert_1_1000px, use about 0.08 to keep the same fine look; 0.2 gives a bold 15 px period.
3. **Plane normal perpendicular to the view direction** gives straight parallel lines, as in Fig. 2. Tilting it toward the camera bends the lines around the form. A large tilt gives concentric ovals, which is what the current big green sphere shows. Give overlapping objects different directions; the red sphere here uses (1,1,0) against (1,−1,0).
4. **e = unit normal × (a / s)**, with **e4 large enough that f ≥ 0** on the object (this works around bug 3).
5. **hb, hf from the object's measured h.** Render once without hatches and read h in shadow and on the lit side. Then set hf = 0.4/(h_lit − h_shadow) and hb = h_shadow + 0.16/hf. That gives about 65% ink in shadow, 25% on the lit side and 0 at the highlight.
6. **(No longer needed: the ring term is off by default now.) Workaround until bug 2 is fixed: a = 1000.** Then r = λ/1000 ≈ 0.01, effectively off. Because b is unchanged when a and e are scaled together, this alters nothing else. After the fix, use a = s·‖e‖ with any ‖e‖.

| Scene / object | h shadow→lit (measured) | spacing | normal | hb | hf |
|---|---|---|---|---|---|
| ass4 blue spheres ×2 | 0.28 → 0.45 | 0.1 | (1,−1,0) | 0.349 | 2.38 |
| ass4 green spheres ×2 | 0.12 → 0.24 | 0.1 | (1,−1,0) | 0.168 | 3.25 |
| ass4 red centre | 0.09 → 0.21 | 0.1 | (1,1,0) | 0.135 | 3.45 |
| ass4 floor (mirror) | 0.089 flat | 0.3 (Leister p.6: mirrors get no hatch or wide hatch) | (1,0,0) | −0.20 | 1.0 (constant 20% ink) |
| desert_1 red sphere | 0.039 flat (back-lit) | 0.2 | (1,−1,0) | 0.099 | 1.0 (constant 55% ink) |
| desert_1 pyramid | 0.000 flat (colour 0, back-lit) | 0.2 | (0,1,1) | 0.01 | 1.0 (constant 50% ink) |

Every lamina uses `a 1000`, `c 0.0` and `d 1.0`. The e values are in the .ray files.

desert_1 caveat: every light sits behind the hatched objects, so Leister's tone term has nothing to work with. The recommended parameters give clean, even hatching but no modelling. For a shaded engraving, add a key light on the camera side. I tried a grey pyramid: h stayed a flat 0.278 (ambient only), so I reverted it.

## Code fix (done: see Status at the top)

1. Give r its own material parameters `a0 c0 d0` in `begin_hatch`, defaulting to c0 = d0 = 0 (off), and compute r once, outside the lamina loop.
2. `b = f/a − floor(f/a)` for all f. This replaces both branches and fixes the f<0 bug.
3. Union: `min(x1, -x2)` (not `1 - x2`), in both places.
4. Add `(h−hb)·hf` and `r·d0` once, after the loop.
5. Optional, for debuggability: warn on unknown tokens in `hatch_set::read` and `lamina::read`, and consider normalising (e1,e2,e3) so that `a` is the world spacing.

Effect on existing scenes:
- Fix 1 changes every hatched scene (the rings disappear).
- Fix 4 changes desert_1_1000px.
- Fixes 2 and 3 change nothing currently rendered.
