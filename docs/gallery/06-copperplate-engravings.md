# Ray-traced copperplate engravings

The final project: hatching lines from stacked 'lamina' planes, line thickness driven by the ray-traced colour (`hf`, `hb`), see the [paper](../final-paper-ray_traced_copperplate_engravings.pdf) and the [slides](../presentation/NPR_final_pres.ppt), after Leister's [Computer Generated Copper Plates](../references/Leister_Computer_Generated_Copper_Plates.pdf). Scenes: `ass4_refract.ray` and `desert_1.ray`.

[Gallery index](README.md)

<table>
<tr>
<td valign="top" width="50%"><a href="images/cp_test.png"><img src="images/cp_test.png" width="100%" alt="cp_test.png"></a><br><sub><b>cp_test.png</b></sub><br>First hatch test: wave-like lines on the slab. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_x.png"><img src="images/cp_x.png" width="100%" alt="cp_x.png"></a><br><sub><b>cp_x.png</b></sub><br>Lamina planes with a larger `e` coefficient. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_xi.png"><img src="images/cp_xi.png" width="100%" alt="cp_xi.png"></a><br><sub><b>cp_xi.png</b></sub><br>Another set of plane coefficients, tighter hatching. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_paper_1.png"><img src="images/cp_paper_1.png" width="100%" alt="cp_paper_1.png"></a><br><sub><b>cp_paper_1.png</b></sub><br>The first engraving used in the paper (also `cp_edges_on_polys.png`). Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_col_2.png"><img src="images/cp_col_2.png" width="100%" alt="cp_col_2.png"></a><br><sub><b>cp_col_2.png</b></sub><br>Coloured engraving: blue ink on the slab, dark red spheres. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_col_cp.png"><img src="images/cp_col_cp.png" width="100%" alt="cp_col_cp.png"></a><br><sub><b>cp_col_cp.png</b></sub><br>Coloured engraving, pink ink. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_black_reflect.png"><img src="images/cp_black_reflect.png" width="100%" alt="cp_black_reflect.png"></a><br><sub><b>cp_black_reflect.png</b></sub><br>Engraving over a reflective black floor. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_1.png"><img src="images/cp_1.png" width="100%" alt="cp_1.png"></a><br><sub><b>cp_1.png</b></sub><br>Engraving of the large glass spheres. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_2.png"><img src="images/cp_2.png" width="100%" alt="cp_2.png"></a><br><sub><b>cp_2.png</b></sub><br>Smaller spheres, zebra floor. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_3.png"><img src="images/cp_3.png" width="100%" alt="cp_3.png"></a><br><sub><b>cp_3.png</b></sub><br>Zebra floor with shadow (also saved in the presentation folder). Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_4.png"><img src="images/cp_4.png" width="100%" alt="cp_4.png"></a><br><sub><b>cp_4.png</b></sub><br>Thinner lines. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_5.png"><img src="images/cp_5.png" width="100%" alt="cp_5.png"></a><br><sub><b>cp_5.png</b></sub><br>Tuning the line thickness. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_6.png"><img src="images/cp_6.png" width="100%" alt="cp_6.png"></a><br><sub><b>cp_6.png</b></sub><br>Dark floor, thin lines (more ink). Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_7.png"><img src="images/cp_7.png" width="100%" alt="cp_7.png"></a><br><sub><b>cp_7.png</b></sub><br>White floor, almost no ink. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_8.png"><img src="images/cp_8.png" width="100%" alt="cp_8.png"></a><br><sub><b>cp_8.png</b></sub><br>Balanced line weight. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_9.png"><img src="images/cp_9.png" width="100%" alt="cp_9.png"></a><br><sub><b>cp_9.png</b></sub><br>Coarser lines. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_10.png"><img src="images/cp_10.png" width="100%" alt="cp_10.png"></a><br><sub><b>cp_10.png</b></sub><br>Coarser lines, reflective spheres. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp.png"><img src="images/cp.png" width="100%" alt="cp.png"></a><br><sub><b>cp.png</b></sub><br>Final engraving of the sphere scene. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cpe_3.png"><img src="images/cpe_3.png" width="100%" alt="cpe_3.png"></a><br><sub><b>cpe_3.png</b></sub><br>Engraving with edges on, big glass spheres. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cpe_4.png"><img src="images/cpe_4.png" width="100%" alt="cpe_4.png"></a><br><sub><b>cpe_4.png</b></sub><br>Edges on, dark floor. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cpe_5.png"><img src="images/cpe_5.png" width="100%" alt="cpe_5.png"></a><br><sub><b>cpe_5.png</b></sub><br>Edges on, grid pattern on the slab. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cpe_6.png"><img src="images/cpe_6.png" width="100%" alt="cpe_6.png"></a><br><sub><b>cpe_6.png</b></sub><br>Edges on, stripes. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cpe_7.png"><img src="images/cpe_7.png" width="100%" alt="cpe_7.png"></a><br><sub><b>cpe_7.png</b></sub><br>Edges on, light floor. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cpe_8.png"><img src="images/cpe_8.png" width="100%" alt="cpe_8.png"></a><br><sub><b>cpe_8.png</b></sub><br>Edges on, stripes. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cpe_9.png"><img src="images/cpe_9.png" width="100%" alt="cpe_9.png"></a><br><sub><b>cpe_9.png</b></sub><br>Edges on, final sphere scene. Scene: [`ass4_refract.ray`](../../scenes/ass4_refract.ray).</td>
<td valign="top" width="50%"><a href="images/cp_desert_1.png"><img src="images/cp_desert_1.png" width="100%" alt="cp_desert_1.png"></a><br><sub><b>cp_desert_1.png</b></sub><br>Engraved desert: striped pyramid, hatched sphere. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/cp_desert_2.png"><img src="images/cp_desert_2.png" width="100%" alt="cp_desert_2.png"></a><br><sub><b>cp_desert_2.png</b></sub><br>Engraved desert with sunset glow and reflection in the floor. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
<td valign="top" width="50%"><a href="images/background.png"><img src="images/background.png" width="100%" alt="background.png"></a><br><sub><b>background.png</b></sub><br>Engraved desert, close crop. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_8.png"><img src="images/desert_8.png" width="100%" alt="desert_8.png"></a><br><sub><b>desert_8.png</b></sub><br>Desert engraving, wide crop. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
<td valign="top" width="50%"><a href="images/desert_9a.png"><img src="images/desert_9a.png" width="100%" alt="desert_9a.png"></a><br><sub><b>desert_9a.png</b></sub><br>Desert engraving, pyramid close-up. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_9b.png"><img src="images/desert_9b.png" width="100%" alt="desert_9b.png"></a><br><sub><b>desert_9b.png</b></sub><br>Desert engraving, final. Scene: [`desert_1.ray`](../../scenes/desert_1.ray).</td>
<td></td>
</tr>
</table>
