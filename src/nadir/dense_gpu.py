"""PatchMatch on the GPU through WebGPU (wgpu-native: Metal on macOS, Vulkan/DX12 on Linux and
Windows). Same algorithm as dense.patchmatch, one WGSL kernel per step; 32-bit floats and a
32-bit hash RNG (PCG, Jarzynski & Olano 2020), so results match the CPU version in accuracy,
not bit for bit."""

import functools

import numpy as np

WGSL = """
struct Params { dims: vec4<u32>, cam: vec4<f32>, range: vec4<f32>, pass_: vec4<u32> }
// dims: w, h, n_src, k_best | cam: f, cx, cy | range: zmin, zmax, scale | pass_: color, iteration, seed, k_min
struct Cam { k: vec4<f32>, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, t: vec4<f32> }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> ref_img: array<f32>;
@group(0) @binding(2) var src_tex: texture_2d_array<f32>;   // r8unorm: hardware bilinear filtering
@group(0) @binding(3) var<storage, read_write> stats: array<vec2<f32>>;   // window mean, sum of squared deviations
@group(0) @binding(4) var<storage, read_write> plane: array<vec4<f32>>;   // normal xyz, depth
@group(0) @binding(5) var<storage, read_write> cost: array<f32>;
@group(0) @binding(6) var<storage, read> cams: array<Cam>;
@group(0) @binding(7) var lin: sampler;

const RADIUS: i32 = 5;
const STEP: i32 = 2;
const NSAMP: f32 = 36.0;

fn at(u: i32, v: i32) -> u32 { return u32(v) * P.dims.x + u32(u); }

fn pcg(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand(seed: u32) -> f32 { return f32(pcg(seed) >> 8u) / 16777216.0; }

fn bilinear(s: u32, x: f32, y: f32) -> f32 {
    let w = f32(P.dims.x);
    let h = f32(P.dims.y);
    if (x < 0.0 || y < 0.0 || x >= w - 1.0 || y >= h - 1.0) { return -1.0; }
    return textureSampleLevel(src_tex, lin, vec2<f32>((x + 0.5) / w, (y + 0.5) / h), i32(s), 0.0).x;
}

fn plane_cost(u: i32, v: i32, n: vec3<f32>, depth: f32) -> f32 {
    let f = P.cam.x;
    let cx = P.cam.y;
    let cy = P.cam.z;
    let d = -(n.x * (f32(u) - cx) / f + n.y * (f32(v) - cy) / f + n.z) * depth;
    let st = stats[at(u, v)];
    if (abs(d) < 1e-9 || st.y < 1e-6) { return 2.0; }
    var c1 = 2.0;
    var c2 = 2.0;
    var c3 = 2.0;
    for (var s = 0u; s < P.dims.z; s++) {
        let cam = cams[s];
        let t = cam.t.xyz;
        let m0 = cam.r0.xyz - t.x * n / d;   // rows of R - t n^T / d
        let m1 = cam.r1.xyz - t.y * n / d;
        let m2 = cam.r2.xyz - t.z * n / d;
        let g0 = vec3<f32>(m0.x / f, m0.y / f, m0.z - (cx * m0.x + cy * m0.y) / f);   // times Kr^-1
        let g1 = vec3<f32>(m1.x / f, m1.y / f, m1.z - (cx * m1.x + cy * m1.y) / f);
        let g2 = vec3<f32>(m2.x / f, m2.y / f, m2.z - (cx * m2.x + cy * m2.y) / f);
        let h0 = cam.k.x * g0 + cam.k.y * g2;   // Ks times
        let h1 = cam.k.x * g1 + cam.k.z * g2;
        var ss = 0.0;
        var ss2 = 0.0;
        var srs = 0.0;
        var ok = true;
        for (var dv = -RADIUS; dv <= RADIUS; dv += STEP) {
            for (var du = -RADIUS; du <= RADIUS; du += STEP) {
                let q = vec3<f32>(f32(u + du), f32(v + dv), 1.0);
                let w = dot(g2, q);
                if (w <= 1e-9) { ok = false; break; }
                let val = bilinear(s, dot(h0, q) / w, dot(h1, q) / w);
                if (val < 0.0) { ok = false; break; }
                ss += val;
                ss2 += val * val;
                srs += ref_img[at(u + du, v + dv)] * val;
            }
            if (!ok) { break; }
        }
        var c = 2.0;
        if (ok) {
            let var_s = ss2 - ss * ss / NSAMP;
            if (var_s > 1e-6) { c = 1.0 - (srs - st.x * ss) / sqrt(st.y * var_s); }
        }
        if (c < c1) { c3 = c2; c2 = c1; c1 = c; } else if (c < c2) { c3 = c2; c2 = c; } else if (c < c3) { c3 = c; }
    }
    let seen = select(0u, 1u, c1 < 2.0) + select(0u, 1u, c2 < 2.0) + select(0u, 1u, c3 < 2.0);
    let k = max(P.pass_.w, min(P.dims.w, seen));
    if (k == 1u) { return c1; }
    if (k == 2u) { return (c1 + c2) * 0.5; }
    return (c1 + c2 + c3) / 3.0;
}

fn facing(n: vec3<f32>, rx: f32, ry: f32) -> vec3<f32> {
    let m = normalize(n);
    if (dot(m, vec3<f32>(rx, ry, 1.0)) > 0.0) { return -m; }
    return m;
}

fn inside(u: i32, v: i32) -> bool {
    return u >= RADIUS && v >= RADIUS && u < i32(P.dims.x) - RADIUS && v < i32(P.dims.y) - RADIUS;
}

fn random_depth(seed: u32) -> f32 {
    return 1.0 / (1.0 / P.range.y + rand(seed) * (1.0 / P.range.x - 1.0 / P.range.y));
}

@compute @workgroup_size(8, 8)
fn ref_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = i32(gid.x);
    let v = i32(gid.y);
    if (!inside(u, v)) { return; }
    var s = 0.0;
    var s2 = 0.0;
    for (var dv = -RADIUS; dv <= RADIUS; dv += STEP) {
        for (var du = -RADIUS; du <= RADIUS; du += STEP) {
            let x = ref_img[at(u + du, v + dv)];
            s += x;
            s2 += x * x;
        }
    }
    stats[at(u, v)] = vec2<f32>(s / NSAMP, s2 - s * s / NSAMP);
}

@compute @workgroup_size(8, 8)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = i32(gid.x);
    let v = i32(gid.y);
    if (!inside(u, v)) { return; }
    let base = (at(u, v) * 16u) ^ P.pass_.z;
    let z = random_depth(base);
    let rx = (f32(u) - P.cam.y) / P.cam.x;
    let ry = (f32(v) - P.cam.z) / P.cam.x;
    let n = facing(vec3<f32>(rand(base + 1u) - 0.5, rand(base + 2u) - 0.5, -1.0), rx, ry);
    plane[at(u, v)] = vec4<f32>(n, z);
    cost[at(u, v)] = plane_cost(u, v, n, z);
}

@compute @workgroup_size(8, 8)
fn sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    // one thread per pixel of this color: with every pixel dispatched, neighboring lanes alternate
    // colors and half of every SIMD group would sit idle
    let v = i32(gid.y);
    let u = 2 * i32(gid.x) + i32((u32(v) + P.pass_.x) % 2u);
    if (!inside(u, v)) { return; }
    let f = P.cam.x;
    let rx = (f32(u) - P.cam.y) / f;
    let ry = (f32(v) - P.cam.z) / f;
    var best = plane[at(u, v)];
    var bc = cost[at(u, v)];
    var nb = array<vec2<i32>, 8>(vec2<i32>(0, -1), vec2<i32>(0, 1), vec2<i32>(-1, 0), vec2<i32>(1, 0),
                                 vec2<i32>(0, -5), vec2<i32>(0, 5), vec2<i32>(-5, 0), vec2<i32>(5, 0));
    for (var k = 0; k < 8; k++) {   // propagation: a neighbor's plane, intersected with this pixel's ray
        let vv = v + nb[k].x;
        let uu = u + nb[k].y;
        if (!inside(uu, vv)) { continue; }
        let q = plane[at(uu, vv)];
        let d = -(q.x * (f32(uu) - P.cam.y) / f + q.y * (f32(vv) - P.cam.z) / f + q.z) * q.w;
        let den = q.x * rx + q.y * ry + q.z;
        if (abs(den) < 1e-9) { continue; }
        let z = -d / den;
        if (z < P.range.x || z > P.range.y) { continue; }
        let c = plane_cost(u, v, q.xyz, z);
        if (c < bc) { bc = c; best = vec4<f32>(q.xyz, z); }
    }
    let scale = P.range.z;
    let base = pcg(at(u, v) * 64u + P.pass_.y * 8u) ^ P.pass_.z;
    for (var k = 0u; k < 3u; k++) {   // refinement: perturbed depth and normal, shrinking with iterations
        let r = base + 4u * k;
        var z = best.w * (1.0 + (rand(r) - 0.5) * 0.4 * scale);
        if (k == 2u) { z = random_depth(r); }
        let n = facing(best.xyz + (vec3<f32>(rand(r + 1u), rand(r + 2u), rand(r + 3u)) - 0.5) * scale, rx, ry);
        if (z < P.range.x || z > P.range.y) { continue; }
        let c = plane_cost(u, v, n, z);
        if (c < bc) { bc = c; best = vec4<f32>(n, z); }
    }
    plane[at(u, v)] = best;
    cost[at(u, v)] = bc;
}
"""


@functools.cache
def _device():
    """(device, pipelines, bind group layout) or None when there is no usable GPU."""
    try:
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None or adapter.info.get("adapter_type") == "CPU":
            return None
        limits = {"max-storage-buffer-binding-size": adapter.limits["max-storage-buffer-binding-size"],
                  "max-buffer-size": adapter.limits["max-buffer-size"]}
        device = adapter.request_device_sync(required_limits=limits)
        module = device.create_shader_module(code=WGSL)
        S, B = wgpu.ShaderStage.COMPUTE, wgpu.BufferBindingType
        entries = [{"binding": 0, "visibility": S, "buffer": {"type": B.uniform}}]
        for b, kind in [(1, B.read_only_storage), (3, B.storage), (4, B.storage),
                        (5, B.storage), (6, B.read_only_storage)]:
            entries.append({"binding": b, "visibility": S, "buffer": {"type": kind}})
        entries.append({"binding": 2, "visibility": S, "texture": {"sample_type": wgpu.TextureSampleType.float,
                                                                    "view_dimension": "2d-array"}})
        entries.append({"binding": 7, "visibility": S, "sampler": {"type": wgpu.SamplerBindingType.filtering}})
        bgl = device.create_bind_group_layout(entries=entries)
        layout = device.create_pipeline_layout(bind_group_layouts=[bgl])
        pipes = {name: device.create_compute_pipeline(layout=layout, compute={"module": module, "entry_point": name})
                 for name in ("ref_stats", "init", "sweep")}
        return device, pipes, bgl
    except Exception:  # noqa: BLE001 — no driver, headless CI, unsupported backend: the CPU path takes over
        return None


def available() -> bool:
    return _device() is not None


def patchmatch(ref, srcs, Kr, Ks, Rrs, trs, zmin, zmax, iters: int = 8, k_best: int = 3, seed: int = 0,
               k_min: int = 2):
    """Same contract as dense.patchmatch."""
    import wgpu
    device, pipes, bgl = _device()
    h, w = ref.shape
    n_src = len(srcs)
    U = wgpu.BufferUsage

    def buf(data, usage):
        return device.create_buffer_with_data(data=np.ascontiguousarray(data), usage=usage)

    cams = np.zeros((n_src, 5, 4), np.float32)
    cams[:, 0, :3] = Ks
    cams[:, 1:4, :3] = Rrs
    cams[:, 4, :3] = trs
    storage = U.STORAGE | U.COPY_SRC | U.COPY_DST
    tex = device.create_texture(size=(w, h, n_src), format=wgpu.TextureFormat.r8unorm,
                                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    device.queue.write_texture({"texture": tex}, np.ascontiguousarray(np.rint(srcs * 255), np.uint8),
                               {"bytes_per_row": w, "rows_per_image": h}, (w, h, n_src))
    sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
    bufs = {1: buf(ref.astype(np.float32), U.STORAGE),
            3: device.create_buffer(size=h * w * 8, usage=storage),
            4: device.create_buffer(size=h * w * 16, usage=storage),
            5: buf(np.full(h * w, 2.0, np.float32), storage), 6: buf(cams, U.STORAGE)}
    # one uniform block per dispatch, copied into the bound uniform before each pass
    passes = [(0, 0, 1.0)] + [(c, it, 0.5 ** it) for it in range(iters) for c in (0, 1)]
    blocks = np.zeros((len(passes), 16), np.float32)
    for k, (color, it, scale) in enumerate(passes):
        blocks[k, :4] = np.array([w, h, n_src, k_best], np.uint32).view(np.float32)
        blocks[k, 4:7] = Kr
        blocks[k, 8:11] = zmin, zmax, scale
        blocks[k, 12:16] = np.array([color, it, seed * 2654435761 % 2 ** 32, k_min], np.uint32).view(np.float32)
    all_params = buf(blocks, U.COPY_SRC)
    params = device.create_buffer(size=64, usage=U.UNIFORM | U.COPY_DST)
    group = device.create_bind_group(layout=bgl, entries=[{"binding": 0, "resource": {"buffer": params}}] + [
        {"binding": b, "resource": {"buffer": bufs[b]}} for b in bufs] + [
        {"binding": 2, "resource": tex.create_view(dimension="2d-array")}, {"binding": 7, "resource": sampler}])
    enc = device.create_command_encoder()
    groups = ((w + 7) // 8, (h + 7) // 8)
    half = ((w + 15) // 16, (h + 7) // 8)  # sweeps: one thread per pixel of the active color
    for k, name in enumerate(["ref_stats", "init"] + ["sweep"] * (len(passes) - 1)):
        enc.copy_buffer_to_buffer(all_params, max(0, k - 1) * 64, params, 0, 64)
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipes[name])
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups(*(half if name == "sweep" else groups))
        cp.end()
    device.queue.submit([enc.finish()])
    plane = np.frombuffer(device.queue.read_buffer(bufs[4]), np.float32).reshape(h, w, 4)
    cost = np.frombuffer(device.queue.read_buffer(bufs[5]), np.float32).reshape(h, w).copy()
    return plane[..., 3].copy(), plane[..., :3].copy(), cost
