# Reflection, gloss and refraction

Mirror reflection, glossy reflection, then refraction through dielectric spheres (assignments 2-4). Refraction follows Shirley's dielectric algorithm, saved in [`docs/notes/refraction-algorithm-shirley.txt`](../notes/refraction-algorithm-shirley.txt).

[Gallery index](README.md)

<table>
<tr>
<td valign="top" width="50%"><a href="images/assignment_2.png"><img src="images/assignment_2.png" width="100%" alt="assignment_2.png"></a><br><sub><b>assignment_2.png</b></sub><br>Assignment 2: mirror reflection of the sphere pair on a black slab. Scene: [`assignment_2.ray`](../../scenes/assignment_2.ray).</td>
<td valign="top" width="50%"><a href="images/assignment_2_b.png"><img src="images/assignment_2_b.png" width="100%" alt="assignment_2_b.png"></a><br><sub><b>assignment_2_b.png</b></sub><br>Assignment 2 with the slab recoloured blue and reflective spheres. Scene: [`assignment_2.ray`](../../scenes/assignment_2.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/assignment_3.png"><img src="images/assignment_3.png" width="100%" alt="assignment_3.png"></a><br><sub><b>assignment_3.png</b></sub><br>Assignment 3: glossy reflection (blurred reflections on the floor). Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
<td valign="top" width="50%"><a href="images/a2ray_gloss0.3_noSuperSampledBlur.png"><img src="images/a2ray_gloss0.3_noSuperSampledBlur.png" width="100%" alt="a2ray_gloss0.3_noSuperSampledBlur.png"></a><br><sub><b>a2ray_gloss0.3_noSuperSampledBlur.png</b></sub><br>Gloss 0.3 without super-sampled blur (also saved as `a2ray_gloss0.3.png`). Scene: [`a2_poly.ray`](../../scenes/a2_poly.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a2ray_gloss0.9_highSpec_noSuperSampledBlur.png"><img src="images/a2ray_gloss0.9_highSpec_noSuperSampledBlur.png" width="100%" alt="a2ray_gloss0.9_highSpec_noSuperSampledBlur.png"></a><br><sub><b>a2ray_gloss0.9_highSpec_noSuperSampledBlur.png</b></sub><br>Gloss 0.9, high specular component, no super-sampled blur (also `a2ray_gloss0.9_highSpecularComponent.png`). Scene: [`a2_poly.ray`](../../scenes/a2_poly.ray).</td>
<td valign="top" width="50%"><a href="images/a2_with_background_reflectance.png"><img src="images/a2_with_background_reflectance.png" width="100%" alt="a2_with_background_reflectance.png"></a><br><sub><b>a2_with_background_reflectance.png</b></sub><br>Reflections that pick up the background colour when a ray misses everything. Scene: [`assignment_2.ray`](../../scenes/assignment_2.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a2_without_background_reflectance.png"><img src="images/a2_without_background_reflectance.png" width="100%" alt="a2_without_background_reflectance.png"></a><br><sub><b>a2_without_background_reflectance.png</b></sub><br>The same scene when missed reflection rays return nothing (compare the floor). Scene: [`assignment_2.ray`](../../scenes/assignment_2.ray).</td>
<td valign="top" width="50%"><a href="images/a3Again.png"><img src="images/a3Again.png" width="100%" alt="a3Again.png"></a><br><sub><b>a3Again.png</b></sub><br>Assignment 3 re-render with blurred, gloss-sampled reflections. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a3_resubmit_out.png"><img src="images/a3_resubmit_out.png" width="100%" alt="a3_resubmit_out.png"></a><br><sub><b>a3_resubmit_out.png</b></sub><br>Output saved in the assignment-3 resubmission. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
<td valign="top" width="50%"><a href="images/a3.png"><img src="images/a3.png" width="100%" alt="a3.png"></a><br><sub><b>a3.png</b></sub><br>Polygon scene with mirror-like faces (the 'triforce' scene). Scene: [`triforce.ray`](../../scenes/triforce.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/daves_mirror_400x400.png"><img src="images/daves_mirror_400x400.png" width="100%" alt="daves_mirror_400x400.png"></a><br><sub><b>daves_mirror_400x400.png</b></sub><br>Dave's mirrors test (400x400): reflective polygons on a dark background. Scene: [`mirror.ray`](../../scenes/mirror.ray).</td>
<td valign="top" width="50%"><a href="images/daves_mirrors.png"><img src="images/daves_mirrors.png" width="100%" alt="daves_mirrors.png"></a><br><sub><b>daves_mirrors.png</b></sub><br>Dave's mirrors test, darker material variant. Scene: [`mirror.ray`](../../scenes/mirror.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/refr_showsBG.png"><img src="images/refr_showsBG.png" width="100%" alt="refr_showsBG.png"></a><br><sub><b>refr_showsBG.png</b></sub><br>First refraction: the red sphere is see-through and shows the background. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_refr.png"><img src="images/ass4_refr.png" width="100%" alt="ass4_refr.png"></a><br><sub><b>ass4_refr.png</b></sub><br>Refraction on a glass slab with a pink sphere inside. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a4_refr_noBlur.png"><img src="images/a4_refr_noBlur.png" width="100%" alt="a4_refr_noBlur.png"></a><br><sub><b>a4_refr_noBlur.png</b></sub><br>Refractive sphere with no blur on the reflections. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_refract.png"><img src="images/ass4_refract.png" width="100%" alt="ass4_refract.png"></a><br><sub><b>ass4_refract.png</b></sub><br>Final refractive sphere scene: tinted glass sphere, gloss on the floor. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a4_1.png"><img src="images/a4_1.png" width="100%" alt="a4_1.png"></a><br><sub><b>a4_1.png</b></sub><br>Refraction experiment 1: glass sphere over a textured floor (400x400, this file was a PPM with a `.png` name, converted). Scene: [`a4_refract_tex.ray`](../../scenes/a4_refract_tex.ray).</td>
<td valign="top" width="50%"><a href="images/a4_2.png"><img src="images/a4_2.png" width="100%" alt="a4_2.png"></a><br><sub><b>a4_2.png</b></sub><br>Refraction experiment 2: reddish glass sphere, black ground. Scene: [`a4_refract_tex.ray`](../../scenes/a4_refract_tex.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a4_3.png"><img src="images/a4_3.png" width="100%" alt="a4_3.png"></a><br><sub><b>a4_3.png</b></sub><br>Refraction experiment 3: reflections and refraction through the sphere. Scene: [`a4_refract_tex.ray`](../../scenes/a4_refract_tex.ray).</td>
<td valign="top" width="50%"><a href="images/a4_4.png"><img src="images/a4_4.png" width="100%" alt="a4_4.png"></a><br><sub><b>a4_4.png</b></sub><br>Refraction experiment 4: same scene, more internal reflection. Scene: [`a4_refract_tex.ray`](../../scenes/a4_refract_tex.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/a4_5.png"><img src="images/a4_5.png" width="100%" alt="a4_5.png"></a><br><sub><b>a4_5.png</b></sub><br>Refraction through a cube of polygons, coloured faces, purple sphere. Scene: [`block_corners.ray`](../../scenes/block_corners.ray).</td>
<td valign="top" width="50%"><a href="images/a4_6.png"><img src="images/a4_6.png" width="100%" alt="a4_6.png"></a><br><sub><b>a4_6.png</b></sub><br>The same cube on a purple background. Scene: [`block_corners.ray`](../../scenes/block_corners.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/out5.png"><img src="images/out5.png" width="100%" alt="out5.png"></a><br><sub><b>out5.png</b></sub><br>Refractive sphere in front of the green sphere, dark red tint. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/mt-a3.png"><img src="images/mt-a3.png" width="100%" alt="mt-a3.png"></a><br><sub><b>mt-a3.png</b></sub><br>Assignment 3 scene rendered with the first multi-threaded build. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/no_mt-a3.png"><img src="images/no_mt-a3.png" width="100%" alt="no_mt-a3.png"></a><br><sub><b>no_mt-a3.png</b></sub><br>The same scene rendered single-threaded, for comparison with the image above. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
<td></td>
</tr>
</table>
