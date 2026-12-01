# Texture-mapped spheres and tone shading

Spheres sample a `.ppm` texture (`texture "sphere_tex.ppm"` in the material block); the world-map texture is in [`scenes/`](../../scenes). The `ass4_tex_wrong*` images are the debugging steps before the mapping was right. Tone shading blends warm and cool colours by the surface normal.

[Gallery index](README.md)

<table>
<tr>
<td valign="top" width="50%"><a href="images/texture_sphere_tex.png"><img src="images/texture_sphere_tex.png" width="100%" alt="texture_sphere_tex.png"></a><br><sub><b>texture_sphere_tex.png</b></sub><br>The texture used by most texture scenes (`sphere_tex.ppm`, a world map, 800x587). Source: [`scenes/sphere_tex.ppm`](../../scenes/sphere_tex.ppm).</td>
<td valign="top" width="50%"><a href="images/texture_tex1.png"><img src="images/texture_tex1.png" width="100%" alt="texture_tex1.png"></a><br><sub><b>texture_tex1.png</b></sub><br>`tex1.ppm`, a second texture file (a 400x400 render). Source: [`scenes/tex1.ppm`](../../scenes/tex1.ppm).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/texture_tex2.png"><img src="images/texture_tex2.png" width="100%" alt="texture_tex2.png"></a><br><sub><b>texture_tex2.png</b></sub><br>`tex2.ppm`, a third test texture (200x200). Not referenced by any current scene.</td>
<td valign="top" width="50%"><a href="images/ass4_tex_wrong1.png"><img src="images/ass4_tex_wrong1.png" width="100%" alt="ass4_tex_wrong1.png"></a><br><sub><b>ass4_tex_wrong1.png</b></sub><br>Texture mapping, wrong: the map radiates from the pole as a starburst. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_tex_wrong2.png"><img src="images/ass4_tex_wrong2.png" width="100%" alt="ass4_tex_wrong2.png"></a><br><sub><b>ass4_tex_wrong2.png</b></sub><br>Texture mapping, still wrong: seams and streaks. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_2_unnormalizedNormal.png"><img src="images/ass4_2_unnormalizedNormal.png" width="100%" alt="ass4_2_unnormalizedNormal.png"></a><br><sub><b>ass4_2_unnormalizedNormal.png</b></sub><br>Result of forgetting to normalise the sphere normal before the lookup. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_1.png"><img src="images/ass4_1.png" width="100%" alt="ass4_1.png"></a><br><sub><b>ass4_1.png</b></sub><br>Texture map on a refractive sphere; textured ground. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_1_b.png"><img src="images/ass4_1_b.png" width="100%" alt="ass4_1_b.png"></a><br><sub><b>ass4_1_b.png</b></sub><br>A simpler version: texture on the near sphere (also saved as `ass4_1 (3).png`). Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_2.png"><img src="images/ass4_2.png" width="100%" alt="ass4_2.png"></a><br><sub><b>ass4_2.png</b></sub><br>Textured sphere, lighter floor. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_3.png"><img src="images/ass4_3.png" width="100%" alt="ass4_3.png"></a><br><sub><b>ass4_3.png</b></sub><br>Textured sphere, dark glass, reflective floor. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_4.png"><img src="images/ass4_4.png" width="100%" alt="ass4_4.png"></a><br><sub><b>ass4_4.png</b></sub><br>Textured translucent slab. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_5.png"><img src="images/ass4_5.png" width="100%" alt="ass4_5.png"></a><br><sub><b>ass4_5.png</b></sub><br>Textured slab with a sphere on top. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_6.png"><img src="images/ass4_6.png" width="100%" alt="ass4_6.png"></a><br><sub><b>ass4_6.png</b></sub><br>Textured slab, far view. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
<td valign="top" width="50%"><a href="images/ass4_7.png"><img src="images/ass4_7.png" width="100%" alt="ass4_7.png"></a><br><sub><b>ass4_7.png</b></sub><br>Green glass sphere over the blue slab. Scene: [`ass4_texture.ray`](../../scenes/ass4_texture.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass4_8.png"><img src="images/ass4_8.png" width="100%" alt="ass4_8.png"></a><br><sub><b>ass4_8.png</b></sub><br>The desert scene with a textured pyramid. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
<td valign="top" width="50%"><a href="images/no_tone_shading_1.png"><img src="images/no_tone_shading_1.png" width="100%" alt="no_tone_shading_1.png"></a><br><sub><b>no_tone_shading_1.png</b></sub><br>Before tone shading: plain Phong with a textured small sphere. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/tone_shading_2.png"><img src="images/tone_shading_2.png" width="100%" alt="tone_shading_2.png"></a><br><sub><b>tone_shading_2.png</b></sub><br>Tone shading, first attempt. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
<td valign="top" width="50%"><a href="images/tone_shading_3.png"><img src="images/tone_shading_3.png" width="100%" alt="tone_shading_3.png"></a><br><sub><b>tone_shading_3.png</b></sub><br>Tone shading, glass sphere becoming translucent. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/tone_shading_4.png"><img src="images/tone_shading_4.png" width="100%" alt="tone_shading_4.png"></a><br><sub><b>tone_shading_4.png</b></sub><br>Tone shading, parameters changed. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
<td valign="top" width="50%"><a href="images/tone_shading_5.png"><img src="images/tone_shading_5.png" width="100%" alt="tone_shading_5.png"></a><br><sub><b>tone_shading_5.png</b></sub><br>Tone shading, dark variant. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/tone_shading_6.png"><img src="images/tone_shading_6.png" width="100%" alt="tone_shading_6.png"></a><br><sub><b>tone_shading_6.png</b></sub><br>Tone shading, lighter variant. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
<td valign="top" width="50%"><a href="images/tone_shading_7.png"><img src="images/tone_shading_7.png" width="100%" alt="tone_shading_7.png"></a><br><sub><b>tone_shading_7.png</b></sub><br>Tone shading, final. Scene: [`tone_shading.ray`](../../scenes/tone_shading.ray).</td>
</tr>
</table>
