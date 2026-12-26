"""tv2 bundle -> solid (manifold3d).  Takes a tv2 design with a plain-tube exhaust and its 3D centre-line layout
(sim/tv2_layout3d.py) and builds the 66 mm body: bore, receiver, closed branch, two exhaust chambers in the free space
between and beside the runs, two plain tubes.  The partition height is solved so that c0 has the model volume (c1 takes the rest).  Reports volumes, minimum gaps and leftovers.
Computed geometry; not yet printed.
Usage: python3 cad/cad_tv2.py <design.json> <layout.json> <out dir>"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, manifold3d as m3, trimesh
from scipy.optimize import minimize
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "sim"))
import tv2, tv2_layout3d as Q
W, RO, RI, H, REC = tv2.WALL, tv2.D_OUT / 2, tv2.D_OUT / 2 - tv2.WALL, tv2.H_OUT, tv2.REC
MF, CS = m3.Manifold, m3.CrossSection
REC_D0, REC_TAPER = 10.7, .05          # mouthpiece receiver: top bore (default; lay["rec_d0"] overrides), taper per mm of depth (as cad.py)


def sweep(P, r, seg=48):
    """tube of circular sections r along points P (parallel transport frames)."""
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; u = np.cross(T[0], [1, .3, .2]); u /= np.linalg.norm(u); V = []; th = np.arange(seg) * 2 * np.pi / seg; k = np.sqrt(np.pi / (seg / 2 * np.sin(2 * np.pi / seg)))
    for p, t, ri in zip(P, T, r): u = u - (u @ t) * t; u /= np.linalg.norm(u); v = np.cross(t, u); V.append(p + k * ri * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))
    n = len(P); V = np.concatenate(V + [P[:1], P[-1:]]); F = []
    i = np.arange(seg); j = (i + 1) % seg
    for q in range(n - 1): a = q * seg; F += [np.c_[a + i, a + j, a + seg + j], np.c_[a + i, a + seg + j, a + seg + i]]
    F += [np.c_[np.full(seg, n * seg), j, i], np.c_[np.full(seg, n * seg + 1), (n - 1) * seg + i, (n - 1) * seg + j]]
    M = MF(m3.Mesh(V.astype(np.float32), np.concatenate(F).astype(np.uint32)))
    assert M.status() == m3.Error.NoError, M.status(); return M if M.volume() > 0 else MF(m3.Mesh(V.astype(np.float32), np.concatenate(F).astype(np.uint32)[:, ::-1]))


def cyl(x, y, z0, z1, r, r2=None): return MF.cylinder(z1 - z0, r, r if r2 is None else r2, 64).translate((x, y, z0))


def grow(P, r):
    """union of convex hulls of consecutive discs: the bore wall (robust where a bend is tighter than r)."""
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; th = np.arange(40) * 2 * np.pi / 40; rings = []; k = 1 / np.cos(np.pi / 40)
    for p, t, ri in zip(P, T, r): u = np.cross(t, [.3, 1, .2]); u /= np.linalg.norm(u); v = np.cross(t, u); rings.append(p + k * ri * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))
    return MF.batch_boolean([MF.hull_points(np.r_[a, b]) for a, b in zip(rings[:-1], rings[1:])], m3.OpType.Add)


def place(mask, zz, g, items, seeds=400):
    """vertical tubes in the free voxel space.  items = [(outer radius, z0, z1, anchor xy or None)].  Greedy with random
    order-free sampling: each tube axis needs a column of free voxels of its outer radius over its height."""
    from scipy import ndimage as nd
    G = np.array(np.meshgrid(g, g, indexing="ij")); cand = []
    for ro, z0, z1, anc in items:
        col = mask[(zz > z0) & (zz < z1)].mean(0) > .985; ins = nd.distance_transform_edt(np.pad(col, 1))[1:-1, 1:-1] * (g[1] - g[0]); c = np.argwhere(ins >= ro - W + .3); q = np.c_[g[c[:, 0]], g[c[:, 1]]] if len(c) else np.zeros((0, 2)); cand.append((q, ins[c[:, 0], c[:, 1]] if len(c) else np.zeros(0)))
    if min(len(q) for q, _ in cand) == 0: return None, [round(float(v.max()), 2) if len(v) else 0. for _, v in cand]
    best = None; rng = np.random.default_rng(0)
    for s in range(seeds):
        P = []; cost = 0.
        for k in np.argsort([len(q) for q, _ in cand]):
            q, ins = cand[k]; ok = np.ones(len(q), bool)
            for kk, xy in P: ok &= np.hypot(*(q - xy).T) >= items[k][0] + items[kk][0] - W
            if not ok.any(): break
            w = np.nonzero(ok)[0]; anc = items[k][3]
            if anc is not None: d = np.hypot(*(q[w] - anc).T); c = w[np.argsort(d)[rng.integers(0, max(1, min(12, len(w))))]]; cost += np.hypot(*(q[c] - anc))
            else: c = w[rng.integers(len(w))]; cost -= .3 * abs(q[c]).sum() * .1
            P.append((k, q[c]))
        else:
            if best is None or cost < best[0]: best = (cost, [xy for _, xy in sorted(P, key=lambda t: t[0])])
    return (best[1] if best else None), [round(float(v.max()), 2) for _, v in cand]


def mitre(M, x, y, z0, on=True):
    """cut the lower end by a 45-degree plane through the axis at z0, lowest at the skin side (self-supporting print)."""
    if not on: return M
    e = np.array([x, y]) / np.hypot(x, y); n = np.array([e[0], e[1], 1.]) / np.sqrt(2); return M.trim_by_plane(tuple(n), float(n @ [x, y, z0]))


TW, TH, TE, TG = 2.0, 1.2, .55, .12      # tongue-and-groove seam: land wanted between holes, tongue height, tongue edge from the hole, glue gap per side


def seam_collar(air, zs):
    """material added inside the air passages near the seam so that every land (hole to hole, hole to skin) is TW wide:
    full from 3.5 mm below the seam to the seam, faded out over 3 mm on both sides.  Chambers give way first, then both bores."""
    add = []; dz = .3; info = {}
    for z in np.arange(zs - 6.5, zs + 3. - 1e-6, dz):
        zm = z + dz / 2; T = TW - 1.0 * max(0., (zs - 3.5 - zm) / 3., (zm - zs) / 3.); D = sorted(air.slice(zm).decompose(), key=lambda q: -q.area()); rd = []
        for q in D: e = np.array(q.bounds()); rd.append(q.area() > .9 * np.pi / 4 * (e[2] - e[0]) * (e[3] - e[1]))        # round = a bore or tube
        new = [q ^ CS.circle(RO - T, 256) for q in D]
        far = lambda i, j: bool((D[i].offset(T, m3.JoinType.Round) ^ D[j]).area() < 1e-4)
        for i in range(len(D)):
            for j in range(len(D)):
                if i == j or far(i, j): continue
                if not rd[i] and rd[j]: new[i] -= D[j].offset(T, m3.JoinType.Round)
        R = m3.JoinType.Round
        for i in range(len(D)):
            for j in range(i):
                if rd[i] != rd[j] or far(i, j): continue
                g = next(u for u in np.arange(.5, T + .05, .02) if (D[i].offset(u, R) ^ D[j]).area() > 1e-5)
                for e in np.arange(0., .6, .06):       # shave both until the land is really T wide
                    a, b = new[i] - D[j].offset((T + g) / 2 + e, R), new[j] - D[i].offset((T + g) / 2 + e, R)
                    if (a.offset(T - .04, R) ^ b).area() < 1e-4: break
                new[i], new[j] = a, b
        new = [n.offset(-.3, R).offset(.3, R) ^ q for q, n in zip(D, new)]        # round the tips: no hairline gaps left beside the added wall
        lay2 = CS.batch_boolean([(q - n if n.area() > .5 else q).offset(.03, m3.JoinType.Miter) for q, n in zip(D, new) if q.area() - n.area() > .02], m3.OpType.Add).simplify(.004)
        if lay2.area() > .01: add.append(lay2.extrude(dz + .01).translate((0, 0, z)))
        if abs(zm - (zs - .15)) < dz / 2: info = dict(holes=len(D), centres=[[round(float(v), 1) for v in np.concatenate([np.array(t) for t in q.to_polygons()]).mean(0)] for q in D], area_before=[round(q.area(), 1) for q in D], area_after=[round(n.area(), 1) for n in new])
    return MF.batch_boolean(add, m3.OpType.Add), info


def seam_split(body, air, zs):
    """body -> (lower part with grooves, cap with tongues printed upside down, seam report).  Glue goes into the grooves."""
    col, info = seam_collar(air, zs); body = body + col; lo = body.trim_by_plane((0, 0, -1), -zs); cap = body.trim_by_plane((0, 0, 1), zs); S = body.slice(zs - .02)
    ton = S.offset(-TE, m3.JoinType.Round) - S.offset(-TE - 1.5, m3.JoinType.Round).offset(.5, m3.JoinType.Round)      # a closed loop round every hole and along the skin
    ton = CS.batch_boolean([q for q in ton.decompose() if q.area() > .8], m3.OpType.Add); ton = ton.offset(-.2, m3.JoinType.Round).offset(.2, m3.JoinType.Round); gro = ton.offset(TG, m3.JoinType.Round)
    cap += ton.extrude(TH + .01).translate((0, 0, zs - TH)); lo -= gro.extrude(TH + .25 + .01).translate((0, 0, zs - TH - .25))
    info.update(z=zs, tongue_area=round(ton.area(), 1), glue_cc=round((gro.area() * (TH + .25) - ton.area() * TH) * 1e-3, 2)); return lo, cap, body, col, ton, gro, info


def vault(M, h, dz=.25):
    """chamber with its flat ceiling edge sloped at 45 degrees over the last h mm (one-piece print without support)."""
    if not h: return M
    zt = M.bounding_box()[5]; out = [M.trim_by_plane((0, 0, -1), -(zt - h))]
    for z in np.arange(zt - h, zt - 1e-6, dz):
        c = M.slice(z + dz / 2).offset(-(z + dz - (zt - h)), m3.JoinType.Round)
        if c.area() > .5: out.append(c.simplify(.01).extrude(dz + .002).translate((0, 0, z - .001)))
    return big(MF.batch_boolean(out, m3.OpType.Add))


def posts(M, xy, r=1.25, flare=3.5):
    """round posts (2.5 mm, opening at 45 degrees to the ceiling) through chamber M at the points xy: they halve the ceiling bridge."""
    b = M.bounding_box(); return MF.batch_boolean([cyl(x, y, b[2] - .5, b[5] + .5, r) + cyl(x, y, b[5] - flare, b[5] + .01, r, r + flare) for x, y in xy], m3.OpType.Add)


def gauge(d=(10.6, 10.8, 11.0), gap=17.):
    """mouthpiece gauge: receivers of three sizes with the real depth and taper; 1, 2, 3 notches at the rim mark them."""
    n = len(d); b = CS.batch_hull([CS.circle(8., 64).translate((k * gap, 0)) for k in (0, n - 1)]).extrude(REC)
    for k, q in enumerate(d):
        b -= cyl(k * gap, 0, -.01, REC + .01, (q - REC_TAPER * REC) / 2, q / 2)
        for i in range(k + 1): b -= MF.cube((1.2, 2., 2.4), True).translate((k * gap + (i - k / 2) * 2.4, -8., REC))
    return b


def split(body, p, lay):
    """two printable parts: lower body (as is) and cap (print upside down); the plane lies below every top bend."""
    n = int(p["runs"]); _, zb, _, _ = Q.unpack(np.array(lay["z"]), n); zs = float(min(zb[1::2])) - 1.; lo = body.trim_by_plane((0, 0, -1), -zs); cap = body.trim_by_plane((0, 0, 1), zs)
    sec = body.slice(zs); hole = []; g = np.arange(-31, 31.1, 1.)      # two 1.9 mm holes for filament dowels where the section is solid
    pts = [np.array(q) for q in sec.to_polygons()]; from_edge = lambda c: min(np.min(np.hypot(*(np.r_[q, q[:1]][:-1] + (np.roll(q, -1, 0) - q) * np.clip((((c - q) * (np.roll(q, -1, 0) - q)).sum(1) / np.maximum(((np.roll(q, -1, 0) - q) ** 2).sum(1), 1e-9)), 0, 1)[:, None] - c).T)) for q in pts)
    inside = lambda c: not (CS.circle(.3, 8).translate(tuple(c)) - sec).area() > .02
    cand = sorted([(from_edge(np.array([x, y])), x, y) for x in g for y in g if x * x + y * y < 31 ** 2 and inside((x, y))], reverse=True); keep = []
    for d, x, y in cand:
        if d > 1.5 and all(np.hypot(x - a, y - b) > 25 for a, b in keep): keep.append((x, y))
        if len(keep) == 3: break
    for x, y in keep: lo -= cyl(x, y, zs - 5, zs + 1, .95); cap -= cyl(x, y, zs - 1, zs + 5, .95)
    return lo, cap.translate((0, 0, -tv2.H_OUT)).rotate((180, 0, 0)), zs, [[float(a), float(b)] for a, b in keep]


DR, DR2, DBOSS = 1.8, 2.3, 7.          # drain bore: radius at the inner end / at the skin, boss length in c1


def rod(x, y, z0, az, d0, d1, r0, r1, up=0.):
    """tapered rod from distance d0 to d1 along azimuth az (degrees) from (x, y), rising by up degrees from its inner end."""
    return MF.cylinder(d1 - d0, r0, r1, 48).rotate((0, 90 - up, 0)).translate((d0, 0, 0)).rotate((0, 0, az)).translate((x, y, z0))


def drains(p, lay, bore):
    """lay["drains"] = {"bore_az": , "c1_az": }: side holes at the lowest point of the first bottom bend and at the c1 floor.
    Each: axis start (x, y, z), azimuth, distance to the skin, distance where the plug tip sits."""
    if not lay.get("drains"): return []
    rise = lambda l: float(np.degrees(np.arctan((DR2 - DR + .1) / l)))        # the taper opens upwards, so the floor below the plug keeps its thickness
    z = np.array(lay["z"]); n = int(p["runs"]); D = lay["drains"]; P, zb, _, _ = Q.unpack(z, n); m = (P[0] + P[1]) / 2; R = np.linalg.norm(P[1] - P[0]) / 2; L = p["L_mm"]
    s = (H - REC - zb[0]) + np.pi * R / 2; a = tv2.radii(p); r = np.interp(s / L, np.linspace(0, 1, len(a)), a); zc = float(zb[0] - R - r + DR - .15); az = D["bore_az"]; e = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
    skin = float(-(e @ m) + np.sqrt((e @ m) ** 2 - m @ m + RO ** 2)); tip = next(d for d in np.arange(2., skin, .1) if (rod(*m, zc, az, d, d + 6., DR + .1, DR + .1) ^ bore).volume() < .02)
    return [dict(name="bore", x=float(m[0]), y=float(m[1]), z=zc, az=az, skin=skin, tip=float(tip), s=float(s), up=rise(skin - tip)), dict(name="c1", x=0., y=0., z=W + DR - .1, az=D["c1_az"], skin=RO, tip=RO - DBOSS, up=rise(DBOSS))]


def plug(d, fit=0.):
    """soft plug (TPU or silicone), standing on its grip: grip 6.4 mm dia x 4 mm (clears the bottom plane), then the tapered stem; fit = extra radius for a press fit."""
    l = d["skin"] - d["tip"]; return MF.cylinder(4., 3.2, 3.2, 64) + MF.cylinder(l + .3, DR2 + fit, DR + fit, 64).translate((0, 0, 3.7))


big = lambda M: sorted(M.decompose(), key=lambda q: -q.volume())[0]


# c1 ends p["c1_top"] mm above the mouth of t1 (default: full height).  Where t2 splits c1 into two columns joined only at the
# bottom, a quarter-wave mode near 650 Hz appears (3D); the layout therefore pushes t2 into the corner (WT2).
def build(p, lay, ns=1000, seg=48, keep=None):
    """8-run (even) layout: the bore ends at the top in c0; t1 goes down through the partition into c1 (bottom); t2 starts high
    in c1 and runs straight down and out through the bottom face (no elbow)."""
    n = int(p["runs"]); assert n % 2 == 0; z = np.array(lay["z"]); L = p["L_mm"]; a = tv2.radii(p); (t1, t2), cc = tv2.tubes(p); rep = {}
    t = np.linspace(0, 1, ns); P, Lt = Q.path(z, n, np.clip(t, 0, 1 - 1e-12)); r = np.interp(t, np.linspace(0, 1, len(a)), a); rep["path_minus_model_mm"] = round(float(Lt - L), 2)
    x0, y0 = P[0, :2]; d0 = float(lay.get("rec_d0", REC_D0)); bore = sweep(P, r, seg) + cyl(x0, y0, H - REC - .01, H + 1, (d0 - REC_TAPER * REC) / 2, (d0 + REC_TAPER) / 2)
    k = np.linspace(0, ns - 1, min(ns, 420)).astype(int); e3 = P[-1]; wall = grow(P[k], r[k] + W) + cyl(x0, y0, H - REC, H, Q.RREC + W); uc, fc, mask, zz, g = Q.usable(p, z); rep["usable_cc"], rep["need_cc"] = round(uc, 1), round(tv2.exhaust_cc(p), 1)
    free = cyl(0, 0, W, H - W, RI) - wall; comp = sorted(free.decompose(), key=lambda c: -c.volume()); free = comp[0]; rep["free_cc"] = round(free.volume() * 1e-3, 1)
    br = []; items = []
    for x, l, d in tv2.branches(p): b = Q.path(z, n, np.array([x]))[0][0]; up = H - b[2] > b[2]; br.append((b, l, d))
    zp = float(e3[2] - W); rep["partition_z"] = round(zp, 1); rep["c0_height"] = round(H - W - zp - W, 1)      # partition top is flush with the end of the bore
    t2v = (0., t2[1])
    t1v = (zp + W - t1[1], zp + W)
    items = [(t2[0] / 2 + W, t2v[0], t2v[1], None), (t1[0] / 2 + W, *t1v, None)]
    for b, l, d in br: lat = 4.; up = (zp - b[2]) > (b[2] - W); items.append((d / 2 + W, b[2] if up else b[2] - (l - lat), min(b[2] + (l - lat), zp - W) if up else b[2], b[:2]))
    if "tubes_xy" in lay: XY, room = [np.array(q) for q in lay["tubes_xy"]], "tv2_layout_full.py"; items = [(e[2] + W, e[0], e[1], None) for e in lay["tubes_ext"]]
    else: XY, room = place(mask, zz, g, items)
    for (b, l, d), e in zip(br, items[2:]):
        if e[2] - e[1] < l - 4.5: rep["warning"] = f"branch {e[2] - e[1] + 4:.1f} mm instead of {l:.1f}"; print("WARNING", rep["warning"])
    rep["tube_room_radius"] = room; rep["tube_radius"] = [round(i[0] - W, 2) for i in items]
    if XY is None: rep["fail"] = "tubes do not fit"; return None, None, rep
    tub = [(XY[k][0], XY[k][1], items[k][1], items[k][2], items[k][0] - W) for k in range(len(items))]; outer = MF.batch_boolean([mitre(cyl(x, y, z0 - (q + W if k == 1 else W), z1 + (W if k > 1 else 0), q + W), x, y, z0, k == 1) for k, (x, y, z0, z1, q) in enumerate(tub)], m3.OpType.Add)      # t2 rises from the bottom face, t1 hangs from the partition
    hole = []; skin = []
    for (b, l, d), (bx, by) in zip(br, XY[2:]):
        zc = b[2] + (d / 2 if tub[2][3] > b[2] + 1 else -d / 2); hp = np.linspace([b[0], b[1], zc], [bx, by, zc], 6); hole.append(sweep(hp, np.full(6, d / 2))); skin.append(sweep(hp, np.full(6, d / 2 + W))); rep.setdefault("branch", []).append(dict(foot=[round(float(v), 1) for v in b], lateral=round(float(np.hypot(bx - b[0], by - b[1])), 1), model_L=round(l, 1)))
    dr = drains(p, lay, bore); boss = [rod(d["x"], d["y"], d["z"], d["az"], d["tip"], d["skin"], DR + 1.5, DR2 + 1.5, d["up"]) for d in dr if d["name"] == "c1"]; outer = MF.batch_boolean([outer] + boss, m3.OpType.Add)
    core = free - outer - MF.batch_boolean(skin, m3.OpType.Add); yc = float(z[-1])
    hv = float(lay.get("vault_c0", 0)); pxy = lay.get("posts_c0", []); pil = lambda M: M - posts(M, pxy) if pxy else M
    def cut(M, vol, extra=None):
        """keep only y > y0 (one open pocket, no slits between the runs), y0 chosen for the wanted volume."""
        lo, hi = yc - 16., RI - 6.; J = (lambda q: q + extra) if extra is not None else (lambda q: q)
        for _ in range(24):
            m = (lo + hi) / 2; v = pil(vault(big(J(M.trim_by_plane((0, 1, 0), m))), hv)).volume(); lo, hi = (m, hi) if v > vol * 1e3 else (lo, m)
        return pil(vault(big(J(M.trim_by_plane((0, 1, 0), lo))), hv)), lo
    c0, rep["c0_cut_y"] = cut(core.trim_by_plane((0, 0, 1), zp + W), cc[0], cyl(e3[0], e3[1], zp + W - .01, H - W, a[-1]) ^ cyl(0, 0, 0, H, RI))
    hv, pxy = float(lay.get("vault_c1", 0)), []
    c1, rep["c1_cut_y"] = cut(core.trim_by_plane((0, 0, -1), -min(zp, items[1][1] + p.get("c1_top", 200.))), cc[1]); rep["yc"] = round(yc, 2)
    rep["chambers_cc"] = [round(q.volume() * 1e-3, 1) for q in (c0, c1)]; rep["model_cc"] = [round(q, 1) for q in cc]; rep["tubes_xyz"] = [[round(float(v), 1) for v in q] for q in tub]
    if keep is not None: keep.update(c0=c0, c1=c1, bore_end=e3, core=core, zp=zp, yc=yc); return None, None, rep
    tin = [mitre(cyl(x, y, z0 - (q + W + .01 if k == 1 else 3. if k == 0 else 0), z1 + (.01 if k < 2 else 0), q), x, y, z0 - .01, k == 1) for k, (x, y, z0, z1, q) in enumerate(tub)]
    near = grow(P[k], r[k] + 1.1) + cyl(x0, y0, H - REC, H, Q.RREC + 1.1)      # a flare never comes closer than 1.1 mm to the bore
    for j in (0, 1): (x, y, _, z1, q), o = tub[j], tub[1 - j]; tin.append(cyl(x, y, z1 - 1.2, z1 + .01, q, q + 1.) - near - cyl(o[0], o[1], o[2] - 1, o[3] + .5, o[4] + 1.1))      # inlets flared 1 mm (the loss model assumes rounded inlets)
    air = MF.batch_boolean([bore, c0, c1] + tin + hole, m3.OpType.Add); body = cyl(0, 0, 0, H, RO) - air
    if dr:
        taper = lambda d, u: DR + (DR2 - DR) * (u - d["tip"]) / (d["skin"] - d["tip"]); hol = [rod(d["x"], d["y"], d["z"], d["az"], d["tip"], d["skin"] + 1., DR, taper(d, d["skin"] + 1.), d["up"]) + rod(d["x"], d["y"], d["z"], d["az"], 0. if d["name"] == "bore" else d["tip"] - 1., d["tip"] + .01, DR, DR) for d in dr]
        body0 = body; rec = [(big(h.trim_by_plane((float(-np.cos(np.radians(d["az"]))), float(-np.sin(np.radians(d["az"]))), 0.), -float(np.cos(np.radians(d["az"])) * d["x"] + np.sin(np.radians(d["az"])) * d["y"] + d["tip"]))) - air) for h, d in zip(hol, dr)]
        rep["drains"] = [dict(d, recess_cc=round(max(q.volume(), 0) * 1e-3, 4), plug_mm=round(d["skin"] - d["tip"], 1)) for d, q in zip(dr, rec)]
        others = [q for q in (c0, c1, *tin, *hole)]; rep["gap_drain"] = [round(hol[0].min_gap(MF.batch_boolean(others, m3.OpType.Add), 6.), 2), round(hol[1].min_gap(MF.batch_boolean([bore, c0, *tin, *hole], m3.OpType.Add), 6.), 2)]; body = body0 - MF.batch_boolean(hol, m3.OpType.Add); air = MF.batch_boolean([air, *rec], m3.OpType.Add)
    rep.update(air_components=len([1 for c in air.decompose() if c.volume() > 1]), body_components=len([1 for c in body.decompose() if c.volume() > 1]), body_cc=round(body.volume() * 1e-3, 1), air_cc=round(air.volume() * 1e-3, 1), size_mm=[RO * 2, RO * 2, H], pla_g=round(body.volume() * 1.24e-3))
    G = lambda A, C: round(A.min_gap(C, 6.), 2); rep["gap_bore_c0_c1"] = [G(bore, c0), G(bore, c1)]; rep["gap_bore_tubes"] = [G(bore, q) for q in tin]; rep["gap_tubes"] = [G(x, y) for i, x in enumerate(tin) for y in tin[i + 1:]]; rep["gap_c0_c1"] = G(c0, c1); rep["gap_hole_c1"] = [G(q, c1) for q in hole]; rep["gap_t2_c0"] = G(tin[0], c0)
    return body, air, rep


def save(M, fn):
    q = M.to_mesh(); trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False).export(fn)


if __name__ == "__main__":
    f = sys.argv[1]; d = json.load(open(f if os.path.exists(f) else os.path.join(ROOT, "sim/results", f)))["tv"]; lay = json.load(open(sys.argv[2])); body, air, rep = build(d, lay); os.makedirs(sys.argv[3], exist_ok=True)
    if body is None: print(json.dumps(rep, indent=0)); sys.exit(1)
    for q in rep.get("drains", []): save(plug(q, .1), os.path.join(sys.argv[3], f"plug_{q['name']}.stl"))
    json.dump(lay, open(os.path.join(sys.argv[3], "layout.json"), "w")); 
    if lay.get("seam"): lo, cap, body, col, _, _, rep["seam"] = seam_split(body, air, float(lay["seam"])); air = air - col; zs, pins = float(lay["seam"]), []; cap = cap.translate((0, 0, -tv2.H_OUT)).rotate((180, 0, 0))
    else: lo, cap, zs, pins = split(body, d, lay)
    rep.update(split_z=round(zs, 1), dowels_xy=pins, parts=[[len([1 for c in q.decompose() if c.volume() > 1]), round(q.volume() * 1e-3, 1)] for q in (lo, cap)]); save(lo, os.path.join(sys.argv[3], "part_lower.stl")); save(cap, os.path.join(sys.argv[3], "part_cap_upside_down.stl")); save(body, os.path.join(sys.argv[3], "body.stl")); save(air, os.path.join(sys.argv[3], "air.stl")); json.dump(rep, open(os.path.join(sys.argv[3], "report.json"), "w"), indent=1); print(json.dumps(rep, indent=0))
