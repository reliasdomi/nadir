"""Exhaustive descriptor matching on the GPU (WebGPU): the same nearest and second-nearest
neighbors as OpenCV's brute-force matcher, so the ratio test and mutual check give the same matches.

One thread per query descriptor keeps its 128 floats in registers; the workgroup streams the
database through 16 KB of shared memory, 32 descriptors at a time (the tiling of a matrix
product, Kirk & Hwu, "Programming Massively Parallel Processors", ch. 5), tracking the two best
dot products. RootSIFT vectors have unit length, so distance^2 = 2 - 2 dot."""

import functools

import numpy as np

from . import dense_gpu

WGSL = """
struct Params { n_query: u32, n_db: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> queries: array<vec4<f32>>;   // 32 vec4 per descriptor
@group(0) @binding(2) var<storage, read> db: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> qidx: array<u32>;            // which query rows to match
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>; // best index (bits), best dot, second dot

// A block of 64 queries x 64 database descriptors per step, 16 x 16 threads, 4 x 4 dot products
// each (rows ty + 16 i, columns tx + 16 j). The 128 dimensions go through shared memory 16 at a time.
var<workgroup> ta: array<vec4<f32>, 256>;   // 64 queries x 4 vec4
var<workgroup> tb: array<vec4<f32>, 256>;   // 64 descriptors x 4 vec4
var<workgroup> red: array<vec4<f32>, 512>;  // 32 rows x 16 tx: best dot, second dot, index (bits); 16 KB in all

@compute @workgroup_size(16, 16)
fn knn2(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let tx = l.x;
    let ty = l.y;
    let q0 = wg.x * 64u;
    var best = -2.0;     // running top-2 of row q0 + lid (threads lid < 64)
    var second = -2.0;
    var arg = 0u;
    for (var d0 = 0u; d0 < P.n_db; d0 += 64u) {
        // acc_i[j]: row ty + 16 i, column tx + 16 j; plain variables, no dynamic indexing (it spills)
        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);
        for (var k0 = 0u; k0 < 32u; k0 += 4u) {
            workgroupBarrier();
            let r = lid / 4u;
            let k = lid % 4u;
            let qr = q0 + r;
            ta[lid] = select(vec4<f32>(0.0), queries[qidx[min(qr, P.n_query - 1u)] * 32u + k0 + k], qr < P.n_query);
            let dr = d0 + r;
            tb[lid] = select(vec4<f32>(0.0), db[min(dr, P.n_db - 1u) * 32u + k0 + k], dr < P.n_db);
            workgroupBarrier();
            for (var kk = 0u; kk < 4u; kk++) {
                let a0 = ta[(ty) * 4u + kk];
                let a1 = ta[(ty + 16u) * 4u + kk];
                let a2 = ta[(ty + 32u) * 4u + kk];
                let a3 = ta[(ty + 48u) * 4u + kk];
                let b0 = tb[(tx) * 4u + kk];
                let b1 = tb[(tx + 16u) * 4u + kk];
                let b2 = tb[(tx + 32u) * 4u + kk];
                let b3 = tb[(tx + 48u) * 4u + kk];
                acc0 += vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
                acc1 += vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
                acc2 += vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
                acc3 += vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
            }
        }
        // each thread: best two of its 4 columns per row; then the owner of each row merges the 16
        // partials, half of the rows at a time (shared memory stays within WebGPU's 16 KB minimum)
        for (var half = 0u; half < 2u; half++) {
            workgroupBarrier();
            for (var h = 0u; h < 2u; h++) {
                let i = half * 2u + h;
                let row_acc = select(select(acc0, acc1, i == 1u), select(acc2, acc3, i == 3u), i >= 2u);
                var b1 = -2.0;
                var b2 = -2.0;
                var a1 = 0u;
                for (var j = 0u; j < 4u; j++) {
                    let c = d0 + tx + 16u * j;
                    let s = select(-2.0, row_acc[j], c < P.n_db);
                    if (s > b1) { b2 = b1; b1 = s; a1 = c; } else if (s > b2) { b2 = s; }
                }
                red[(ty + 16u * h) * 16u + tx] = vec4<f32>(b1, b2, bitcast<f32>(a1), 0.0);
            }
            workgroupBarrier();
            if (lid / 32u == half && lid < 64u) {
                let r = lid % 32u;
                for (var t = 0u; t < 16u; t++) {
                    let v = red[r * 16u + t];
                    if (v.x > best) { second = max(best, v.y); best = v.x; arg = bitcast<u32>(v.z); }
                    else { second = max(second, v.x); }
                }
            }
        }
    }
    let row = q0 + lid;
    if (lid < 64u && row < P.n_query) { out[row] = vec4<f32>(bitcast<f32>(arg), best, second, 0.0); }
}
"""


@functools.cache
def _pipeline():
    """(device, pipeline, bind group layout) or None without a GPU."""
    gpu = dense_gpu._device()
    if gpu is None:
        return None
    import wgpu
    device = gpu[0]
    S, B = wgpu.ShaderStage.COMPUTE, wgpu.BufferBindingType
    kinds = [B.uniform, B.read_only_storage, B.read_only_storage, B.read_only_storage, B.storage]
    bgl = device.create_bind_group_layout(entries=[{"binding": b, "visibility": S, "buffer": {"type": k}}
                                                   for b, k in enumerate(kinds)])
    layout = device.create_pipeline_layout(bind_group_layouts=[bgl])
    pipe = device.create_compute_pipeline(layout=layout, compute={"module": device.create_shader_module(code=WGSL),
                                                                  "entry_point": "knn2"})
    return device, pipe, bgl


def available() -> bool:
    return _pipeline() is not None


class Matcher:
    """Descriptors live on the GPU (uploaded once per image, `keep` most recent images cached)."""

    def __init__(self, desc: list[np.ndarray], keep: int = 256):
        import wgpu
        self.device, self.pipe, self.bgl = _pipeline()
        self.desc, self.keep, self.bufs = desc, keep, {}
        self.U = wgpu.BufferUsage

    def _buf(self, i: int):
        if i in self.bufs:
            self.bufs[i] = self.bufs.pop(i)
        else:
            if len(self.bufs) >= self.keep:  # ponytail: LRU of image buffers (~5 MB each)
                self.bufs.pop(next(iter(self.bufs))).destroy()
            d = np.ascontiguousarray(self.desc[i], np.float32)
            self.bufs[i] = self.device.create_buffer_with_data(data=d if len(d) else np.zeros((1, 128), np.float32),
                                                               usage=self.U.STORAGE)
        return self.bufs[i]

    def knn2(self, qi: int, di: int, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For descriptors `rows` of image qi (all by default): index of the nearest descriptor in
        image di, and the distances to the nearest and second nearest."""
        rows = np.arange(len(self.desc[qi]), dtype=np.uint32) if rows is None else rows.astype(np.uint32)
        n, m = len(rows), len(self.desc[di])
        if n == 0 or m == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
        d = self.device
        params = d.create_buffer_with_data(data=np.array([n, m, 0, 0], np.uint32), usage=self.U.UNIFORM)
        idx = d.create_buffer_with_data(data=rows, usage=self.U.STORAGE)
        out = d.create_buffer(size=n * 16, usage=self.U.STORAGE | self.U.COPY_SRC)
        group = d.create_bind_group(layout=self.bgl, entries=[
            {"binding": 0, "resource": {"buffer": params}}, {"binding": 1, "resource": {"buffer": self._buf(qi)}},
            {"binding": 2, "resource": {"buffer": self._buf(di)}}, {"binding": 3, "resource": {"buffer": idx}},
            {"binding": 4, "resource": {"buffer": out}}])
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups((n + 63) // 64)  # 64 queries per workgroup
        cp.end()
        d.queue.submit([enc.finish()])
        res = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(n, 4)
        dist = np.sqrt(np.maximum(2 - 2 * res[:, 1:3], 0))
        return res[:, 0].view(np.uint32).astype(np.int64), dist[:, 0], dist[:, 1]

    def match(self, i: int, j: int, ratio: float = 0.8) -> np.ndarray:
        """Same contract as matching.match_descriptors: ratio test, then mutual best only."""
        if len(self.desc[i]) < 2 or len(self.desc[j]) < 2:
            return np.zeros((0, 2), np.int32)
        nn, d1, d2 = self.knn2(i, j)
        q = np.flatnonzero(d1 < ratio * d2)
        cand = np.unique(nn[q])
        back = np.full(len(self.desc[j]), -1, np.int64)
        back[cand] = self.knn2(j, i, cand)[0]
        keep = back[nn[q]] == q
        return np.column_stack([q[keep], nn[q][keep]]).astype(np.int32)
