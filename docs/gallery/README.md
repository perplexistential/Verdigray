# MoRayTracer gallery

Renders from the 2007 Advanced Computer Graphics course project, plus the experiments that led there. Click a topic. The `.ray` file named in each caption is the scene it came from where that could be told; the scene files were edited between renders, so a current scene may not reproduce an old image exactly.

Back to the [project README](../../README.md).

## [Early versions (assignments 1-2)](01-early-versions.md)

<a href="01-early-versions.md"><img src="images/part1.png" height="160" alt="Early versions (assignments 1-2)"></a>

The first renders from the 2007 Advanced Computer Graphics course: flat spheres, then Phong shading, then polygons and a pyramid. (8 images)

## [Reflection, gloss and refraction](02-reflection-and-refraction.md)

<a href="02-reflection-and-refraction.md"><img src="images/assignment_2.png" height="160" alt="Reflection, gloss and refraction"></a>

Mirror reflection, glossy reflection, then refraction through dielectric spheres (assignments 2-4). (25 images)

## [Stochastic super-sampling, glossy blur and motion blur](03-supersampling-and-motion-blur.md)

<a href="03-supersampling-and-motion-blur.md"><img src="images/ass3_2.png" height="160" alt="Stochastic super-sampling, glossy blur and motion blur"></a>

Each pixel is split into `n x n` jittered samples (`n` is the `n` value of the view block in the `.ray` file). (19 images)

## [Texture-mapped spheres and tone shading](04-textures-and-tone-shading.md)

<a href="04-textures-and-tone-shading.md"><img src="images/texture_sphere_tex.png" height="160" alt="Texture-mapped spheres and tone shading"></a>

Spheres sample a `.ppm` texture (`texture "sphere_tex.ppm"` in the material block); the world-map texture is in [`scenes/`](../../scenes). (22 images)

## [Silhouette edges](05-silhouette-edges.md)

<a href="05-silhouette-edges.md"><img src="images/edges_1.png" height="160" alt="Silhouette edges"></a>

Edge lines on spheres and polygons (`edge_color` in the material block): the first step towards the engraving look. (14 images)

## [Ray-traced copperplate engravings](06-copperplate-engravings.md)

<a href="06-copperplate-engravings.md"><img src="images/cp_test.png" height="160" alt="Ray-traced copperplate engravings"></a>

The final project: hatching lines from stacked 'lamina' planes, line thickness driven by the ray-traced colour (`hf`, `hb`), see the [paper](../final-paper-ray_traced_copperplate_engravings.pdf) and the [slides](../presentation/NPR_final_pres.ppt), after Leister's [Computer Generated Copper Plates](../references/Leister_Computer_Generated_Copper_Plates.pdf). (31 images)

## [The desert scene](07-desert-scene.md)

<a href="07-desert-scene.md"><img src="images/desI.png" height="160" alt="The desert scene"></a>

The scene the author kept coming back to: a pyramid, a sunset, glass spheres and a reflective floor. (17 images)

## [Leftover render outputs](08-scratch-outputs.md)

<a href="08-scratch-outputs.md"><img src="images/lastrender_v1.png" height="160" alt="Leftover render outputs"></a>

`outfile.ppm` files that were left behind in the repo and in the old archives: whatever the last render was when the author saved. (11 images)
