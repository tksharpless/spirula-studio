# Cube skybox

`background_mode skybox` with `background_skybox_format cube` learns the sky
as a cube map of the world ray direction, beside the `sh` and spherical
Voronoi (`sv`, `sv_1`) formats. It is a research format, Vulkan only: the
CUDA launchers throw.

## The function

    rgb(d) = max(base(d) + delta(d) + 0.5, 0)

`base` and `delta` are cubes of RGB texels sampled bilinearly
(`core/Cubemap.h`). Both are stored before the +0.5, as the SH skybox is, so
zeros are mid-grey.

- `base` is fixed. It comes from `background_image`, an equirectangular
  PNG or JPEG in the model's training axes (+Z at the centre, +X a quarter
  turn right, +Y up: `background.webp` as written with
  `background_export_y_up` off). Its 8-bit values go through the background
  colour's display-to-working conversion (the gamut matrix is not inverted).
  Its face is a quarter of the image's width, which keeps the image's
  resolution at the equator; each texel averages 2x2 bilinear samples.
  Pixels with alpha below half are unseen, and texels that see none take a
  degree-2 SH fit of the rest. With no image there is no base. The `sh`
  format starts from a least-squares SH fit of the same image.
- `delta` is what trains: Adam at `background_cube_lr` (2e-3, constant) over
  a cube of `background_cube_size` (32) texels a face edge, 2.8 degrees a
  texel at 32.

So a base keeps its detail and training adds a smooth correction. Two
things keep it smooth:

1. Its resolution. A bilinear 32-cube cannot hold anything finer than a few
   degrees, and a pixel's gradient spreads over its four texels.
2. A Laplacian term. Before Adam, each texel's gradient gets
   `background_cube_smooth * sum over its 4 neighbours (delta - neighbour)`,
   the gradient of `smooth / 2 * sum over neighbour pairs (difference)^2`
   (each pair counted from both ends). Texels no camera sees get only this
   term, so Adam moves them towards their neighbours at about the learning
   rate: changes diffuse out from what is seen.

The photometric gradient of a texel is a sum over the pixels it covers, of
the loss's per-pixel gradient, about 1e-3 per unit of colour error at 32 for
a megapixel image. The default smoothing weight, 0.01, makes a 0.1 step
between neighbours cost about as much.

## Layout

Faces are +X -X +Y -Y +Z -Z with OpenGL's face axes, flat
`[face][row][col][3]`. A bilinear tap past a face's edge takes the texel its
direction lands in on the next face, so lookups have no seams; the smoothing
term finds neighbours the same way. `core/Cubemap.h` holds this for the host
and the test; `backend/vulkan/shaders/background_cube.slang` repeats it.

## Kernels

`background_cube.slang` has three entries, workgroups of 128 threads:

- `background_cube_fwd`, a thread per pixel, rows of 128.
- `background_cube_bwd`, the same layout. The image gradient is rebuilt as
  for every skybox (`kernels/background/SkyboxImageGrad.h`) and zeroed where
  the clamp cut in. Lanes of a subgroup that hit the same texel sum their
  share and one adds it: a pass per distinct texel, a handful at 32 a face,
  rather than 12 contended atomics a pixel.
- `background_cube_smooth`, a thread per delta texel, adding into the
  gradient before the optimizer step.

The backward also sums, per delta texel, the bilinear weight of every pixel
that looks at it (coverage) and that weight times the pixel's transmittance,
over the whole run, into `eng.bg_sky.cube_vis` (`[6][n][n][2]`, saved with
the checkpoint). Their ratio is how much of the background the splats leave
visible in that direction: where it is near zero the delta gets no gradient
however it is tuned. Pixels the random draw covers count for neither.

The image lives in the alias arena as before
([vram-high-res.md](vram-high-res.md#the-skybox-lives-in-the-arena)): the
forward renders into the tile-intersect phase, the backward renders again into
the image-backward phase.

## Sky behind the foreground

A prior stacked from the photos has the nearby foreground baked in, a dark
band around the sky. Where splats at a tree or roof edge turn partly
transparent, that band shows through as dark fog and halos, and thinning
distant splats only exposed more of it. `tools/background/extend_sky.py`
fills the band with the nearest sky's colour, but only in front of content
the SfM points put near the cameras, so distant houses keep theirs. On an
outdoor capture it gave cleaner distant detail than the plain prior, at
scores within run-to-run noise.

## Clearing splats off the background

A skybox is a light field term, not geometry: two views in one direction may
share a texel whenever they see the same colour, even of different walls. Left
alone, splats cover such areas first and the sky then learns only the gaps.
`background_clear_weight` adds weight * mean(m * (1 - T)), where
m = exp(-(e / background_clear_tolerance)^2) and e is the largest channel
difference between the photo and the background alone pushed through PPISP and
the display encode. Its only gradient is -weight * m / N on T, so splats thin
where the background already shows the photo; m is held constant. It works on
the SH or cube skybox (SH degree 0 is a learned flat colour), skips pixels
under a draw, ignores the bilateral grid, and needs the fused appearance chain
on Vulkan (`appearance_chain.slang`, `_app_clear_grad`).
`appearance_parity check` compares it with the forward.

## Opacity far from the cameras

Outdoors, splats far beyond the geometry the cameras can resolve tend to grow
into large faint haze that stands in front of the sky and distant buildings,
doing the skybox's job. `far_opacity_reg` raises the per-splat opacity penalty
with distance: the opacity_reg weight gains far_opacity_reg * w(d) / N, where
d bounds from below the distance to the nearest camera and w is a smoothstep
from 0 at `far_opacity_near` to 1 at `far_opacity_far`, both in multiples of
the cameras' median distance from their centroid. A distant splat then keeps
its opacity only if the photo's detail pays for it; plain sky and haze fade to
the background. It goes through Adam with the other per-splat terms, so it is
weighed against each splat's own data gradient, and it is constant over the
run, unlike opacity_reg's decay. Indoors almost every splat lies within
far_opacity_near, so it does nothing there.

The engine builds the camera clusters once per dataset
(`_far_opacity_build` in `EngineOptim.cpp`): up to 64 farthest-point seeds
over the camera centres, each with the radius of the cameras nearest it, so
min(|x - c| - r) never overstates the distance. They ride in
`SplatVisitState` to all four optimizer kernels; `far_opacity_weight` is in
`core/SplatVisitState.h` and `backend/vulkan/shaders/visit.slang`.
`far_opacity_reg_test` checks it against opacity_reg on one backend;
`fpbo_parity` and `optimgeo_parity` cover it across the two.

## The background class

Distance alone thins the wrong splats outdoors: small sharp distant ones
(branches) fade first, while large haze earns its keep. `bg_class_reg`
measures what a background can stand in for instead. The viewing volume is
the camera hull scaled by `bg_sweet_scale` about the centroid, plus
`bg_sweet_margin` times the 60th-percentile distance from a splat to its
nearest camera, covered by up to 64 balls: the dataset's `bubbles.ply`
(`adopt_viewing_volume` in `TrainerCore.cpp`), rebuilt for the run alone
when the two flags differ from their defaults. Seen from a splat, the balls
span its parallax; its long axis's FWHM over its distance from the centroid
is its blur. Where blur / parallax
passes `bg_class_lo` the opacity_reg weight gains a smoothstep up to
bg_class_reg / N at `bg_class_hi`, times (blur / footprint)^2 capped at 16,
so a splat pays roughly per pixel it covers. Splats inside a ball, or with
parallax of 60 degrees or more, are never penalized. `bg_class_start` and
`bg_class_stop` bound it in steps. `bg_class_weight` sits beside
`far_opacity_weight`; the same tests cover it.

The viewers use the same balls; see `docs/notes/viewer-navigation.md`.
`tools/bubbles/build_bubbles.py` builds them from a COLMAP model, and
with `--classify` colours a trained .ply by class: on test8dec the penalty
lost to the plain cube prior, so the classes stay a diagnostic.

## Checkpoints and the viewer

The delta is `eng.bg_sky.cube_delta`, its Adam moments `cube_g1`/`cube_g2`,
and the base `eng.bg_sky.cube_base`, so a resume or an export needs no image.
A resume takes the format and sizes from the checkpoint. `background.webp`
renders base plus delta, at least twice the larger face high
([webp-export.md](webp-export.md)); the photo and video renderer draws a
model's sky at the same size. state.json's background mode is `cube`, with
`cube_size` and `cube_base_size`.

A checkpoint holds one skybox format; a resume takes whichever it holds.

## Checking it

`background_cube_parity check` compares the kernels with a CPU reference on
`core/Cubemap.h` over pinhole and fisheye rays, with and without a base and
a draw mask, plus the smoothing term and the seam neighbours; `bench` times
forward and backward. `engine/background_checkpoint` covers save, resume,
export and scene slots.
