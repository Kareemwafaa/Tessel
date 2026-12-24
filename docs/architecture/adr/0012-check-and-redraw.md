# ADR 0012: Check and redraw, a mode that looks at the photo again

- Status: experimental, selectable next to the default
- Date: 2026-12-22

## Context

The [benchmark](../../benchmark-results.md) shows where quality is lost. With perfect views,
InstantMesh gets 97.8% of the surface right (F@0.1); with the views Zero123++ draws, 78.7%. The
drawing is the weak link, not the reconstruction.

Reading the pipeline explains part of it. The photo is used once, to condition the drawing. After
that nothing compares the result with it: a view that contradicts the photo, or the other five
views, is reconstructed like any other. The photo's pixels never reach the model either. Its texture
comes from six 320 px drawings, and small text is lost.

## Options

1. **Replace the drawing model** with a newer, larger one. Probably the biggest single gain, but it
   replaces the pipeline rather than improving it, and some candidates have licences that exclude
   whole countries (Hunyuan3D-2.1: the EU, the UK and South Korea).
2. **Draw several times and pick the best.** Simple, but each try costs a full drawing, and one try
   is rarely best everywhere.
3. **Optimise the mesh against the photo** by gradient descent. It improves the side the photo shows
   and can distort the rest.
4. **Check the mesh against the photo, and redraw only what is contradicted.**

## Decision

Option 4, as a separate mode (`reconstructor=redraw`). The default stays InstantMesh until the
head-to-head numbers say otherwise.

**The camera is unknown, so solve for it.** Zero123++ fixes where its own cameras are but accepts a
photo from any height. We search for the pose from which the mesh looks most like the photo
(analysis by synthesis): outline overlap plus colour difference.

**Redraw locally.** Contradicted cells restart from a noised render of the mesh wearing the photo's
colours (SDEdit, Meng et al., 2022). The other cells are reset to the original drawing, at the
matching noise level, after every step (RePaint, Lugmayr et al., 2022). All six views share one
canvas and one self-attention, so the new parts are drawn to fit the kept ones.

**The render is a hint, not the answer.** Using renders directly as the new views is known to make
results worse (3D-Adapter, Chen et al., 2024): they repeat the mesh's own errors. Hence the high
noise.

**Never trust a round blindly.** A round replaces the previous best only if it agrees better with
the photo. The score leans on the photo (75%), because views that were redrawn from a mesh agree
with that mesh almost by construction.

**Paint the photo last**, only where the solved camera, the outline and the local colours support it.
In a test on a synthetic object with perfect geometry, painting raised the front view from 25.0 to
29.7 dB, but a camera one degree off lowered it to 22.4 dB. Hence the refinement and the trust map.

## Consequences

- About two minutes instead of one (estimate), and no extra models to download.
- The photo cannot vouch for the back. There, only disagreement between the views triggers a redraw.
- The score is a proxy. The benchmark stores it next to the true error of every round, so it can be
  checked rather than believed.
- Weights, thresholds and noise levels are reasoned starting values. Tuning them needs GPU runs, on
  objects other than the 30 benchmark objects.
- The mode needs a cut-out. Without background removal it behaves like InstantMesh.

## Update, 2026-12-24: what the score can see

In the first GPU run, all four redraws on the first two objects were rejected, with gains of 0.002 or
less against the 0.003 needed. To see what such a number means, the score was measured on three
synthetic objects with a known error, and again with that error completely fixed:

| Error | Score gained by fixing it (box, bottle, blob) |
| --- | --- |
| Bump on the outline the photo shows | +0.031, +0.032, +0.025 |
| Bump on the front | +0.006, +0.013, +0.003 |
| Depth squashed to 75% | +0.001, +0.002, +0.002 |
| Bump on the back | -0.001, +0.003, -0.000 |

So the score sees outlines, and hardly sees depth or the back. The photo contains little about them,
and the solved camera moves to hide part of the rest. Both real objects already matched the photo's
outline at 0.98, which leaves the errors the score is blind to.

A lower threshold is not the answer: there, fixing an error can lower the score, so it would accept
good and bad redraws alike. Whether the redraws help, and whether another signal (agreement with the
round's own views, or with the first ones) knows it, has to come from real runs. The benchmark
now reports both. Until then the threshold stays, and on objects like these the mode returns
InstantMesh's shape with the photo painted on.

## Related work

Feeding a 3D reconstruction back into the diffusion model is an active idea: Ouroboros3D, Cycle3D
and 3D-Adapter do it inside the sampling loop, with retrained models. This mode uses the existing
models as they are and adds the photo as a judge that decides where to redraw and what to keep.
