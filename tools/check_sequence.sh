#!/bin/bash
# check_sequence.sh [MRAY [FLAGS...]]: are the pictures of one `mray --sequence` the same bytes as those of a
# fresh process each? (default: ./mray; e.g. tools/check_sequence.sh ./mray --gpu)
# One scene (a textured mesh, a PPM texture, relief, glass, skin, hair, a moving ball) with another view, crop, size,
# seed, sample count and light, then with files changed on disk while the sequence runs. Compares the 8-bit picture
# and the linear floats, and that the surfaces were kept, or read again, where they should be.
set -u
mray=$(realpath "${1:-$(dirname "$0")/../mray}"); shift
# the scenes differ in n, so fixed sampling, unless a quality is asked for
case " $* " in *" --quality "*) flags=(--no-denoise "$@");; *) flags=(--no-denoise --sampling fixed "$@");; esac
trap '' PIPE
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT; cd "$D" || exit 1
mkdir seq one

# file versions: a and b of the same size in bytes, so only the time stamp tells them apart
quad(){ printf 'v -2 0 %s\nv 2 0 %s\nv 2 2 %s\nv -2 2 %s\nvt 0 0\nvt 2 0\nvt 2 2\nvt 0 2\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n' "$1" "$1" "$1" "$1"; }
ppm(){ printf 'P3\n2 2\n255\n%s\n' "$1"; }
# a checkered PNG, stored without compression; ImageMagick's, as the other tools
png(){ magick -size 64x64 pattern:checkerboard -fill "$1" -colorize 60 -define png:compression-level=0 -define png:exclude-chunks=all "PNG24:$2"; }
quad -1.5 > wall.obj;  png red wall.png;  ppm '255 0 0  0 255 0  0 0 255  255 255 0' > floor.ppm

# scene FILE EYE COI XRES N LIGHT BALLCOLOUR FRAMEWORDS
scene(){ cat > "$1" <<END
begin_frame
  integrator path
  max_bounces 4
  tonemap agx
  $8
  begin_view
    eye $2
    coi $3
    up 0 1 0
    vwidth 4
    focal 4
    aspect 1.5
    xres $4
    n $5
  end_view
  begin_scene
    background .2 .25 .3
    $6
    # a comment with begin_mesh in it, and end_mesh
    begin_poly
      vertex -3 0 3
      vertex 3 0 3
      vertex 3 0 -3
      vertex -3 0 -3
      poly 0 1 2 3
      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
      begin_material
        color .8 .8 .8
        ambient 0 0 0
        phong 5
        texture "floor.ppm"
      end_material
    end_poly
    begin_mesh
      file wall.obj
      begin_material
        color 1 1 1
        ambient 0 0 0
        phong 10
        texture_map wall.png
      end_material
    end_mesh
    begin_sphere
      position -1.1 .5 0
      radius .5
      begin_material
        color $7
        ambient 0 0 0
        phong 20
      end_material
    end_sphere
    begin_hair
      on_previous
      count 300
      length .25
      root_width .02
      tip_width .004
      seed 3
      begin_material
        hair_color .3 .15 .06
      end_material
    end_hair
    begin_sphere
      position 0 .5 .6
      radius .45
      begin_material
        color 1 1 1
        ambient 0 0 0
        phong 100
        refract_index 1.5
        refract_extinct 1 1 1
      end_material
    end_sphere
    begin_poly
      vertex .9 1.2 -.6
      vertex 1.6 1.2 -.6
      vertex 1.6 1.8 -.6
      vertex .9 1.8 -.6
      vertex .9 1.2 0
      vertex 1.6 1.2 0
      vertex 1.6 1.8 0
      vertex .9 1.8 0
      poly 0 3 2 1
      poly 4 5 6 7
      poly 0 1 5 4
      poly 3 7 6 2
      poly 0 4 7 3
      poly 1 2 6 5
      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
      begin_material
        color .9 .6 .5
        ambient 0 0 0
        phong 10
        subsurface 1 .4 .2 .2 .9
      end_material
    end_poly
    begin_sphere
      position 1.2 .5 0
      radius .4
      time_xform 1 0 0 .2  0 1 0 .1  0 0 1 0  0 0 0 1
      begin_material
        color .2 .6 .3
        ambient 0 0 0
        phong 30
      end_material
    end_sphere
  end_scene
end_frame
END
}
E="0 1.4 6"; C="0 .7 0"; B=".9 .6 .5"
L1="begin_light position 2 4 3 color 2 2 1.8 end_light"; L2="begin_light position -2 3 4 size 1 1 normal 1 -2 -2 color 1 1.6 2 end_light"
# name, K (kept) or R (read again), LIST words, then what changes on disk just before
scene first.ray "$E" "$C" 120 2 "$L1" "$B" "";        all="first:R:"
scene view.ray  "2 2 5" "$C" 120 2 "$L1" "$B" "";     all+=" view:K:"
scene crop.ray  "$E" "-.6 .6 0" 72 2 "$L1" "$B" "";   all+=" crop:K:"
cp first.ray seed.ray;                                all+=" seed:K:seed=7"
scene n.ray     "$E" "$C" 120 3 "$L1" "$B" "";        all+=" n:K:"
scene light.ray "$E" "$C" 120 2 "$L2" "$B" "";        all+=" light:K:"
scene fog.ray   "$E" "$C" 120 2 "$L1 fog_density .05" "$B" "exposure .5"; all+=" fog:K:"
scene ball.ray  "$E" "$C" 120 2 "$L1" ".2 .3 .9" "";  all+=" ball:R:"
cp ball.ray same.ray;                                 all+=" same:K:"
cp ball.ray tex.ray;                                  all+=" tex:R:"
cp ball.ray ppm.ray;                                  all+=" ppm:R:"
cp ball.ray mesh.ray;                                 all+=" mesh:R:"
cp ball.ray gone.ray;                                 all+=" gone:R:"
cp first.ray back.ray;                                all+=" back:R:"
change(){ case $1 in
	tex)  png blue wall.png;;
	ppm)  ppm '0 0 255  255 0 0  255 255 0  0 255 0' > floor.ppm;;
	mesh) quad -0.9 > wall.obj;;
	gone) rm wall.obj;;
	back) quad -1.5 > wall.obj;;
esac; }
fresh(){ local s=1 w; for w in $2; do case $w in seed=*) s=${w#seed=};; esac; done
	"$mray" "${flags[@]}" --seed "$s" --linear-out "one/$1.pfm" < "$1.ray" > "one/$1.ppm" 2> "one/$1.log"; }

# the sequence reads each scene from a pipe: opening it means the pictures before are done, so the
#  files can be changed there; the fresh process then runs on the same files, before the next change
for p in $all; do IFS=: read -r k _ w <<< "$p"; mkfifo "seq/$k.ray"; echo "seq/$k.ray seq/$k.ppm linear=seq/$k.pfm $w"; done > list
"$mray" "${flags[@]}" --seed 1 --sequence list 2> seq/log & run=$!
# should it stop early, whoever waits to write to it is let go
( while kill -0 $run 2>/dev/null; do sleep .2; done; for f in seq/*.ray; do timeout 2 cat "$f" > /dev/null & done; wait ) &
for p in $all; do IFS=: read -r k _ w <<< "$p"
	kill -0 $run 2>/dev/null || break
	exec 4> "seq/$k.ray"
	change "$k"; fresh "$k" "$w"
	cat "$k.ray" >&4 2> /dev/null; exec 4>&-
done
wait $run; rc=$?; bad=0; [ $rc = 0 ] || { echo "the sequence ended with code $rc"; tail -3 seq/log; bad=1; }
for p in $all; do IFS=: read -r k want _ <<< "$p"
	got=$(tr '\r' '\n' < seq/log | awk -v f="seq/$k.ray" '/^sequence: frame/{on=$4==f} on&&/: kept$/{k=1} END{print k?"K":"R"}')
	if [ -s "one/$k.pfm" ] && cmp -s "one/$k.pfm" "seq/$k.pfm" && cmp -s "one/$k.ppm" "seq/$k.ppm"; then p=same; else p=DIFFERENT; bad=1; fi
	[ "$got" = "$want" ] || { p="$p, surfaces $got, not $want"; bad=1; }
	echo "$k: $p ($([ "$got" = K ] && echo kept || echo read))"
done
# the check itself: pictures that should differ from the first do
for k in view seed light ball; do cmp -s one/first.pfm one/$k.pfm && { echo "$k: no different from the first, so it checks nothing"; bad=1; }; done
for p in "ball tex" "tex ppm" "ppm mesh" "mesh gone"; do set -- $p; cmp -s one/$1.pfm one/$2.pfm && { echo "$2: the changed file does not show"; bad=1; }; done
[ -n "${KEEP:-}" ] && cp -r one seq "$KEEP"/
[ $bad = 0 ] && echo "check_sequence: all the same"; exit $bad
