# Stochastic super-sampling, glossy blur and motion blur

Each pixel is split into `n x n` jittered samples (`n` is the `n` value of the view block in the `.ray` file). Every sample also gets a random time, which gives motion blur ('temporal' sampling) and soft glossy reflections. The desert comparison at the bottom shows what sample count buys, and costs: the 256-spp render took **20.2 hours** on one thread in 2007 ([log](../notes/desert_256spp_render_log.txt)).

[Gallery index](README.md)

<table>
<tr>
<td valign="top" width="50%"><a href="images/ass3_2.png"><img src="images/ass3_2.png" width="100%" alt="ass3_2.png"></a><br><sub><b>ass3_2.png</b></sub><br>Assignment 3: glossy reflection, spatial sampling. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
<td valign="top" width="50%"><a href="images/ass3_temp.png"><img src="images/ass3_temp.png" width="100%" alt="ass3_temp.png"></a><br><sub><b>ass3_temp.png</b></sub><br>Temporal sampling: the spheres move during the exposure and smear. Scene: [`ass3_temporal.ray`](../../scenes/ass3_temporal.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/ass3_temp2.png"><img src="images/ass3_temp2.png" width="100%" alt="ass3_temp2.png"></a><br><sub><b>ass3_temp2.png</b></sub><br>Temporal sampling, second pass with a different motion. Scene: [`ass3_temporal.ray`](../../scenes/ass3_temporal.ray).</td>
<td valign="top" width="50%"><a href="images/glossy_AA16.png"><img src="images/glossy_AA16.png" width="100%" alt="glossy_AA16.png"></a><br><sub><b>glossy_AA16.png</b></sub><br>Glossy reflections with 16 samples per pixel. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/timexforms_16spp.png"><img src="images/timexforms_16spp.png" width="100%" alt="timexforms_16spp.png"></a><br><sub><b>timexforms_16spp.png</b></sub><br>Time transforms (motion) at 16 spp. Scene: [`ass3_temporal.ray`](../../scenes/ass3_temporal.ray).</td>
<td valign="top" width="50%"><a href="images/timexforms_gloss_pyramid.png"><img src="images/timexforms_gloss_pyramid.png" width="100%" alt="timexforms_gloss_pyramid.png"></a><br><sub><b>timexforms_gloss_pyramid.png</b></sub><br>Time transforms plus gloss on the pyramid scene (sun and tan floor). Scene: [`desert.ray`](../../scenes/desert.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/pyramid_spat_temp.png"><img src="images/pyramid_spat_temp.png" width="100%" alt="pyramid_spat_temp.png"></a><br><sub><b>pyramid_spat_temp.png</b></sub><br>Pyramid with spatial + temporal sampling. Scene: [`pyramid.ray`](../../scenes/pyramid.ray).</td>
<td valign="top" width="50%"><a href="images/pyramid_spat_temp_gloss.png"><img src="images/pyramid_spat_temp_gloss.png" width="100%" alt="pyramid_spat_temp_gloss.png"></a><br><sub><b>pyramid_spat_temp_gloss.png</b></sub><br>The same with gloss added. Scene: [`pyramid.ray`](../../scenes/pyramid.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/spatial_temporal_spheres_polys_AA16spp.png"><img src="images/spatial_temporal_spheres_polys_AA16spp.png" width="100%" alt="spatial_temporal_spheres_polys_AA16spp.png"></a><br><sub><b>spatial_temporal_spheres_polys_AA16spp.png</b></sub><br>Spheres and polygons with spatial + temporal sampling at 16 spp. Scene: [`ass3_original.ray`](../../scenes/ass3_original.ray).</td>
<td valign="top" width="50%"><a href="images/sp_600_s_t_g.png"><img src="images/sp_600_s_t_g.png" width="100%" alt="sp_600_s_t_g.png"></a><br><sub><b>sp_600_s_t_g.png</b></sub><br>Sphere field at 600x600, spatial + temporal + gloss. Scene: [`sp.ray`](../../scenes/sp.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/sp_coi0,0,0_stg.png"><img src="images/sp_coi0,0,0_stg.png" width="100%" alt="sp_coi0,0,0_stg.png"></a><br><sub><b>sp_coi0,0,0_stg.png</b></sub><br>Sphere field with the centre of interest at the origin. Scene: [`sp.ray`](../../scenes/sp.ray).</td>
<td valign="top" width="50%"><a href="images/top_left_green_sphere_is_glossy.png"><img src="images/top_left_green_sphere_is_glossy.png" width="100%" alt="top_left_green_sphere_is_glossy.png"></a><br><sub><b>top_left_green_sphere_is_glossy.png</b></sub><br>Sphere field where only the top-left green sphere is glossy. Scene: [`sp.ray`](../../scenes/sp.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_no_anti-aliasing.png"><img src="images/desert_no_anti-aliasing.png" width="100%" alt="desert_no_anti-aliasing.png"></a><br><sub><b>desert_no_anti-aliasing.png</b></sub><br>Desert, no anti-aliasing. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
<td valign="top" width="50%"><a href="images/desert_x1000_01spp.png"><img src="images/desert_x1000_01spp.png" width="100%" alt="desert_x1000_01spp.png"></a><br><sub><b>desert_x1000_01spp.png</b></sub><br>Desert at 1000 px, 1 sample per pixel (also saved as `desert_x1000_1spp.png`). Scene: [`desert.ray`](../../scenes/desert.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_x1000_16spp.png"><img src="images/desert_x1000_16spp.png" width="100%" alt="desert_x1000_16spp.png"></a><br><sub><b>desert_x1000_16spp.png</b></sub><br>Desert at 1000 px, 16 spp. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
<td valign="top" width="50%"><a href="images/desert_x1000_256spp_20.2Hours.png"><img src="images/desert_x1000_256spp_20.2Hours.png" width="100%" alt="desert_x1000_256spp_20.2Hours.png"></a><br><sub><b>desert_x1000_256spp_20.2Hours.png</b></sub><br>Desert at 1000 px, 256 spp. 20.2 hours. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_1spp_16x12.png"><img src="images/desert_1spp_16x12.png" width="100%" alt="desert_1spp_16x12.png"></a><br><sub><b>desert_1spp_16x12.png</b></sub><br>1 spp at 16x12 (the file is a large uncompressed export, 2.5 MB). Scene: [`desert.ray`](../../scenes/desert.ray).</td>
<td valign="top" width="50%"><a href="images/desert_25spp_6x6.png"><img src="images/desert_25spp_6x6.png" width="100%" alt="desert_25spp_6x6.png"></a><br><sub><b>desert_25spp_6x6.png</b></sub><br>25 spp, 6x6 block. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
</tr>
<tr>
<td valign="top" width="50%"><a href="images/desert_25spp_1280x800.png"><img src="images/desert_25spp_1280x800.png" width="100%" alt="desert_25spp_1280x800.png"></a><br><sub><b>desert_25spp_1280x800.png</b></sub><br>25 spp at 1280x800. Scene: [`desert.ray`](../../scenes/desert.ray).</td>
<td></td>
</tr>
</table>
