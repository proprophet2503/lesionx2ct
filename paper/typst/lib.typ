// Shared macros and hand-drawn figures for main.typ
#import "@preview/cetz:0.4.2"

// Set to false for the camera-ready version: hides every TODO/TBD marker.
#let showtodos = true
#let todo(body) = if showtodos { text(fill: red, weight: "bold")[[TODO: #body]] }
#let tbd = if showtodos { text(fill: red, weight: "bold")[TBD] } else [--]
#let diceD = $"Dice"_"dense"$

// Booktabs-style table: thick top/bottom rules, thin rule under the header.
#let btable(header-rows: 1, ..args) = {
  let named = (inset: (x: 3pt, y: 2pt)) + args.named()
  table(
    stroke: (x, y) => (
      top: if y == 0 { 0.8pt } else { none },
      bottom: if y == header-rows - 1 { 0.5pt } else { none },
    ),
    ..named,
    ..args.pos(),
    table.hline(stroke: 0.8pt),
  )
}

// Dashed placeholder box for results that do not exist yet.
#let phbox(h, body) = rect(
  width: 100%, height: h, radius: 2pt,
  stroke: (paint: gray, dash: "dashed", thickness: 0.6pt),
  fill: luma(250),
  align(center + horizon, text(size: 6.5pt, fill: gray.darken(30%), body)),
)

// ---------------------------------------------------------------- colors
#let c-panel = luma(245)
#let c-mod = rgb("#2e8b57")      // our modifications (green dashed)
#let c-data = rgb("#1f5aa6")     // data flow
#let c-cond = rgb("#c77700")     // conditioning flow
#let c-loss = rgb("#c0392b")     // loss
#let c-real = rgb("#7d3c98")     // real-CXR path

// ---------------------------------------------------------------- Fig. 1
#let framework-figure() = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  set-style(stroke: 0.5pt)
  let node(pos, w, h, body, name: none, fill: white, stroke: 0.5pt + black) = {
    let (x, y) = pos
    rect((x - w / 2, y - h / 2), (x + w / 2, y + h / 2), radius: 0.08,
      fill: fill, stroke: stroke, name: name)
    content(pos, align(center, text(size: 6pt, body)))
  }
  let panel(x0, x1, title) = {
    rect((x0, 0.0), (x1, 5.3), radius: 0.15, fill: c-panel, stroke: 0.4pt + luma(190))
    content(((x0 + x1) / 2, 5.08), text(size: 6.5pt, weight: "bold", title))
  }
  let arr(..pts, col: c-data, dash: none) = line(..pts,
    stroke: (paint: col, thickness: 0.7pt, dash: dash), mark: (end: ">", fill: col, size: 0.14))
  let modstroke = (paint: c-mod, thickness: 0.8pt, dash: "dashed")

  panel(0.0, 2.6, [① TB CT data])
  panel(2.8, 6.0, [② Views])
  panel(6.2, 9.8, [③ Dual-view conditioning])
  panel(10.0, 14.6, [④ Latent diffusion (fine stage)])
  panel(14.8, 18.0, [⑤ Lesion-aware evaluation])

  // ① data
  node((1.3, 4.25), 2.2, 0.8, [TB Portals CT \ 1,558 patients, \ 5 countries])
  node((1.3, 2.75), 2.2, 0.8, [Lung-aware cube \ 320--480 mm *(M1)*], stroke: modstroke)
  node((1.3, 1.15), 2.2, 0.7, [$y in RR^(128^3)$ (HU)])
  arr((1.3, 3.85), (1.3, 3.15))
  arr((1.3, 2.35), (1.3, 1.5))

  // ② views
  node((4.4, 4.25), 2.8, 0.8, [Cone-beam DRR \ $I_"PA"$, $I_"LAT"$])
  node((4.4, 2.75), 2.8, 0.8, [Pre-processing hook \ $cal(T)$: clip + USM *(M3)*], stroke: modstroke)
  node((4.4, 1.15), 2.8, 0.75, [Ⓐ real CXR → framing \ alignment + CUT], stroke: (paint: c-real, thickness: 0.6pt))
  arr((2.4, 1.15), (2.7, 1.15), (2.7, 4.25), (3.0, 4.25))
  arr((4.4, 3.85), (4.4, 3.15))
  arr((4.4, 1.525), (4.4, 2.35), col: c-real, dash: "dashed")
  content((4.85, 1.9), text(size: 5.5pt, fill: c-real)[PA])

  // ③ conditioning
  node((8.0, 4.25), 2.6, 0.8, [$cal(N)$, back-proj. $cal(B)_v$, $sum$, $E_(b p)$ \ → $c_"dual"$])
  node((8.0, 2.75), 2.6, 0.8, [frozen coarse $f_c$ → $cal(P)_45$ \ → $E_45$ → $c_45$])
  node((8.0, 1.15), 2.6, 0.75, [*M4*: frozen $f_c$ synthesizes \ lateral $tilde(I)_"LAT"$ from PA], stroke: modstroke)
  arr((5.8, 2.75), (6.35, 2.75), (6.35, 4.25), (6.7, 4.25))
  arr((5.8, 2.6), (6.1, 2.6), (6.1, 1.15), (6.7, 1.15), col: c-mod, dash: "dashed")
  arr((9.3, 1.15), (9.55, 1.15), (9.55, 3.95), (9.3, 3.95), col: c-mod, dash: "dashed")
  arr((8.0, 3.85), (8.0, 3.15), col: c-cond)

  // ④ diffusion
  circle((10.6, 2.75), radius: 0.22, fill: white, name: "cat")
  content((10.6, 2.75), text(size: 6pt)[C])
  arr((9.3, 4.45), (10.6, 4.45), (10.6, 2.97), col: c-cond)
  arr((9.3, 2.75), (10.38, 2.75), col: c-cond)
  node((10.6, 1.15), 0.9, 0.6, [noisy \ $z_t$])
  arr((10.6, 1.45), (10.6, 2.53))
  node((12.1, 2.75), 1.7, 0.9, [*$f_theta$* fine U-Net \ trainable *(M2)*], fill: rgb("#fff4e0"))
  arr((10.82, 2.75), (11.25, 2.75))
  node((12.1, 4.25), 1.7, 0.75, [$hat(y) = D_(c t)(hat(z)_0)$ \ 100 steps])
  arr((12.1, 3.2), (12.1, 3.875))
  node((13.75, 1.15), 1.5, 0.7, [frozen VQ-GAN \ $z_0 = E_(c t)(y)$])
  node((13.75, 2.75), 1.5, 1.0, [*M5* loss \ $cal(L)_w = EE[w dot.o$ \ $(z_0 - hat(z)_0)^2]$],
    stroke: (paint: c-loss, thickness: 0.8pt, dash: "dashed"))
  line((12.95, 2.75), (13.0, 2.75), stroke: (paint: c-loss, thickness: 0.8pt, dash: "dashed"))
  arr((13.75, 1.5), (13.75, 2.3), col: c-loss, dash: "dashed")
  content((12.98, 2.55), anchor: "north", text(size: 5.5pt)[$hat(z)_0$])

  // y feeds the loss and the evaluation along the bottom
  arr((1.3, 0.8), (1.3, 0.3), (13.75, 0.3), (13.75, 0.8))
  arr((13.75, 0.3), (16.4, 0.3), (16.4, 0.75))
  content((7.6, 0.45), text(size: 5.5pt, fill: c-data)[reference CT $y$])

  // ⑤ evaluation
  arr((12.95, 4.25), (15.25, 4.25))
  content((14.1, 4.45), text(size: 5.5pt)[$hat(y)$])
  node((16.4, 4.25), 2.9, 0.8, [Body mask $M_b$: \ $"SSIM"_"body"$, LPIPS])
  node((16.4, 2.75), 2.9, 0.8, [Lung mask $M_l$: \ $"MAE"_"lung"$, $"PSNR"_"lung"$, Dice])
  node((16.4, 1.15), 2.9, 0.75, [Dense region $D$ (HU $> -600$): \ #diceD, recall; AE ceiling], fill: rgb("#fdecea"))
  arr((16.4, 3.85), (16.4, 3.15))
  arr((16.4, 2.35), (16.4, 1.525))
})

// ---------------------------------------------------------------- Fig. 2
#let cube-figure() = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let panel(dx, label, cube-cy, cube-side, caption-text) = {
    // body outline and lungs (coronal)
    rect((dx + 0.2, 0.0), (dx + 3.2, 4.2), radius: 0.6, fill: luma(235), stroke: 0.4pt)
    circle((dx + 1.2, 2.9), radius: (0.5, 0.95), fill: luma(150), stroke: 0.3pt)
    circle((dx + 2.2, 2.9), radius: (0.5, 0.95), fill: luma(150), stroke: 0.3pt)
    // bowel / gastric gas
    circle((dx + 2.1, 0.9), radius: (0.35, 0.22), fill: luma(90), stroke: none)
    circle((dx + 1.3, 0.6), radius: (0.25, 0.15), fill: luma(90), stroke: none)
    // cube
    let h = cube-side / 2
    rect((dx + 1.7 - h, cube-cy - h), (dx + 1.7 + h, cube-cy + h),
      stroke: (paint: c-loss, thickness: 0.9pt, dash: "dashed"))
    line((dx + 0.05, cube-cy), (dx + 0.35, cube-cy), stroke: (paint: c-loss, thickness: 0.8pt))
    content((dx + 1.7, -0.3), text(size: 6.5pt)[#label #caption-text])
  }
  panel(0, [(a)], 2.25, 2.7, [reference center])
  content((1.7, 3.95), text(size: 5.5pt, fill: c-loss)[apex cut])
  panel(3.8, [(b)], 2.9, 3.1, [lung-aware center])
})

// ---------------------------------------------------------------- Fig. 3
#let scatter-figure() = {
  let pts = (
    ("B0", 0.504, 0.365), ("clip", 0.502, 0.372), ("BCET", 0.491, 0.346),
    ("CLAHE", 0.488, 0.357), ("Nyúl", 0.488, 0.356), ("Gauss", 0.503, 0.364),
    ("USM .3", 0.505, 0.367), ("USM .5", 0.505, 0.368), ("JPEG", 0.504, 0.365),
    ("3D mask", 0.506, 0.365), ("clip+USM", 0.502, 0.375), ("comb.", 0.492, 0.348),
  )
  let (x0, x1, y0, y1) = (0.485, 0.509, 0.343, 0.379)
  let (W, H) = (7.0, 3.3)
  let px(x) = (x - x0) / (x1 - x0) * W
  let py(y) = (y - y0) / (y1 - y0) * H
  cetz.canvas(length: 1cm, {
    import cetz.draw: *
    rect((0, 0), (W, H), stroke: 0.5pt)
    for x in (0.485, 0.49, 0.495, 0.5, 0.505) {
      line((px(x), 0), (px(x), 0.08), stroke: 0.4pt)
      content((px(x), -0.18), text(size: 6pt, str(x)))
    }
    for y in (0.35, 0.36, 0.37) {
      line((0, py(y)), (0.08, py(y)), stroke: 0.4pt)
      line((0, py(y)), (W, py(y)), stroke: (paint: luma(225), thickness: 0.3pt))
      content((-0.08, py(y)), anchor: "east", text(size: 6pt, str(y)))
    }
    content((W / 2, -0.5), text(size: 7pt)[$"SSIM"_"body"$])
    content((-0.75, H / 2), angle: 90deg, text(size: 7pt)[#diceD])
    let offs = ("USM .5": (0.0, 0.17), "USM .3": (0.15, -0.17), "B0": (-0.25, 0.1),
      "JPEG": (-0.3, -0.15), "3D mask": (0.1, -0.17), "Gauss": (-0.15, -0.17),
      "clip": (0.0, -0.17), "clip+USM": (0.0, 0.17), "Nyúl": (0.2, 0.15), "CLAHE": (0.3, -0.12),
      "BCET": (0.0, -0.17), "comb.": (0.3, 0.0))
    for (name, x, y) in pts {
      let col = if name == "B0" { black } else if name == "clip+USM" { c-mod } else { c-data }
      circle((px(x), py(y)), radius: 0.06, fill: col, stroke: none)
      let (dx, dy) = offs.at(name, default: (0.0, 0.17))
      content((px(x) + dx, py(y) + dy), text(size: 5pt, fill: col, name))
    }
  })
}

// ---------------------------------------------------------------- Fig. 4
#let bars-figure() = cetz.canvas(length: 1cm, {
  import cetz.draw: *
  let groups = ([$"SSIM"_"body"$], [$"Dice"_"lung"$], [#diceD])
  let data = (
    ("B0", (0.503, 0.913, 0.366)),
    ("E1", (0.556, 0.921, 0.392)),
    ("E2", (0.556, 0.921, 0.393)),
    ("E3", (0.408, 0.862, 0.308)),
    ("E4", (0.407, 0.863, 0.309)),
  )
  let cols = (luma(120), rgb("#6baed6"), c-data, rgb("#fdae6b"), c-cond)
  let H = 3.0       // height for value 1.0
  let bw = 0.22
  let gw = 2.3
  // axis
  line((0, 0), (7.2, 0), stroke: 0.5pt)
  line((0, 0), (0, H + 0.1), stroke: 0.5pt)
  for v in (0, 0.25, 0.5, 0.75, 1.0) {
    line((-0.06, v * H), (0, v * H), stroke: 0.4pt)
    content((-0.1, v * H), anchor: "east", text(size: 5.5pt, str(v)))
    if v > 0 { line((0, v * H), (7.2, v * H), stroke: (paint: luma(220), thickness: 0.3pt)) }
  }
  for (g, gname) in groups.enumerate() {
    let x0 = 0.3 + g * gw
    for (i, (name, vals)) in data.enumerate() {
      let x = x0 + i * (bw + 0.04)
      rect((x, 0), (x + bw, vals.at(g) * H), fill: cols.at(i), stroke: none)
      content((x + bw / 2, vals.at(g) * H + 0.1), angle: 90deg, anchor: "west",
        text(size: 4.5pt, str(vals.at(g))))
    }
    content((x0 + 2.5 * (bw + 0.04), -0.2), text(size: 6.5pt, gname))
  }
  // AE ceiling for dense Dice
  let xc = 0.3 + 2 * gw - 0.1
  line((xc, 0.709 * H), (xc + 1.6, 0.709 * H), stroke: (paint: c-loss, thickness: 0.8pt, dash: "dashed"))
  content((xc + 0.8, 0.709 * H + 0.15), text(size: 5pt, fill: c-loss)[AE ceiling 0.709])
  // legend
  for (i, (name, _)) in data.enumerate() {
    let x = 0.5 + i * 1.0
    rect((x, H + 0.35), (x + 0.2, H + 0.5), fill: cols.at(i), stroke: none)
    content((x + 0.27, H + 0.425), anchor: "west", text(size: 6pt, name))
  }
})

// ---------------------------------------------------------------- Fig. 5
#let qual-figure() = {
  let heads = ([Frontal input], [Ground-truth CT], [B0], [E2], [E4], [3D lung rendering])
  let rows = ([A: cavity], [B: consol.], [C: minimal])
  grid(
    columns: (0.35cm,) + (1fr,) * 6,
    gutter: 3pt,
    [], ..heads.map(h => align(center, text(size: 7pt, weight: "bold", h))),
    ..rows.map(r => (
      align(center + horizon, rotate(-90deg, reflow: true, text(size: 6.5pt, r))),
      ..range(6).map(_ => phbox(1.9cm)[placeholder]),
    )).flatten(),
  )
}
