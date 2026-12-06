use super::*;
use crate::gpu;
use crate::test_gpu::gpu;

/// CPU mirror of `compute_octahedron_pos_from_cbt_uv` (octahedron.wgsl).
fn octahedron_position(uv: [f64; 2]) -> [f64; 3] {
    let sign = |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
    let (mut x, mut y) = (2.0 * uv[0] - 1.0, 2.0 * uv[1] - 1.0);
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = (sign(x) * (1.0 - y.abs()), sign(y) * (1.0 - x.abs()));
    }
    [x, y, z]
}

fn uv64(v: [f32; 2]) -> [f64; 2] {
    [v[0] as f64, v[1] as f64]
}

/// Twice the signed area (> 0: counter-clockwise).
fn signed_area2(t: &[[f64; 2]; 3]) -> f64 {
    let (a, b, c) = (t[0], t[1], t[2]);
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn close(a: [f64; 2], b: [f64; 2], eps: f64) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps
}

/// Edges in the order of the neighbor slots: prev (v0, v1), next (v1, v2), twin (v2, v0).
fn edges(t: &UvTriangle) -> [([f64; 2], [f64; 2]); 3] {
    let v = t.v.map(uv64);
    [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])]
}

fn slots(n: &Neighbors) -> [u32; 3] {
    [n.prev, n.next, n.twin]
}

#[test]
fn octahedron_base_mesh_is_conforming() {
    let mesh = BaseMesh::octahedron();
    assert_eq!(mesh.depth(), 3);
    assert_eq!(mesh.root_heap_id(0), 8);
    let same_point = |a: [f64; 2], b: [f64; 2]| {
        let (p, q) = (octahedron_position(a), octahedron_position(b));
        (0..3).all(|k| (p[k] - q[k]).abs() < 1e-12)
    };
    for (i, (tri, n)) in mesh.triangles.iter().zip(&mesh.neighbors).enumerate() {
        let v = tri.v.map(uv64);
        assert!(signed_area2(&v) > 0.0, "face {i} must be counter-clockwise");
        // Longest edge v2 -> v0.
        let len2 = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
        assert!(len2(v[2], v[0]) > len2(v[0], v[1]) && len2(v[2], v[0]) > len2(v[1], v[2]));

        for (edge, &j) in edges(tri).iter().zip(&slots(n)) {
            // The neighbor points back to us, across the same edge of the octahedron (in the
            // opposite direction, both faces being counter-clockwise).
            let back: Vec<usize> = slots(&mesh.neighbors[j as usize])
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == i as u32)
                .map(|(slot, _)| slot)
                .collect();
            assert_eq!(back.len(), 1, "face {j} must reference face {i} exactly once");
            let other = edges(&mesh.triangles[j as usize])[back[0]];
            assert!(
                same_point(edge.0, other.1) && same_point(edge.1, other.0),
                "faces {i} and {j} don't share their edge on the octahedron"
            );
        }
        assert_eq!(mesh.neighbors[n.twin as usize].twin, i as u32, "twins are mutual");
    }
}

#[test]
fn decode_halves_and_keeps_winding() {
    let mesh = BaseMesh::octahedron();
    let d0 = mesh.depth();
    for (i, base) in mesh.triangles.iter().enumerate() {
        let base_area = signed_area2(&base.v.map(uv64));
        assert_eq!(decode_triangle(base, d0, mesh.root_heap_id(i as u32)), base.v.map(uv64));
        for depth in 0..8u32 {
            for path in 0..1u64 << depth {
                let heap_id = mesh.root_heap_id(i as u32) << depth | path;
                let t = decode_triangle(base, d0, heap_id);
                let area = signed_area2(&t);
                assert!((area - base_area / (1u64 << depth) as f64).abs() < 1e-12, "{heap_id}: area {area}");

                // The children split the triangle in two halves: the parent centroid is the
                // mean of the children's ones.
                let centroid = |t: [[f64; 2]; 3]| {
                    [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0]
                };
                let (c0, c1) = (
                    centroid(decode_triangle(base, d0, heap_id * 2)),
                    centroid(decode_triangle(base, d0, heap_id * 2 + 1)),
                );
                assert!(close(centroid(t), [(c0[0] + c1[0]) / 2.0, (c0[1] + c1[1]) / 2.0], 1e-12));
            }
        }
    }
}

const SHADER_TEST_DECODE: &str = r#"
@group(0) @binding(0) var<storage, read> u_heap_ids: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> u_base_mesh: array<UvTriangle>;
@group(0) @binding(2) var<storage, read_write> u_out: array<UvTriangle>;
@group(0) @binding(3) var<storage, read_write> u_base_index: array<u32>;

@compute @workgroup_size(64)
fn decode(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (i >= arrayLength(&u_heap_ids)) {
        return;
    }
    let heap_id = u_heap_ids[i];
    let base = bisector_base_index(heap_id);
    u_base_index[i] = base;
    u_out[i] = bisector_decode_triangle(heap_id, u_base_mesh[base]);
}
"#;

#[test]
fn gpu_decode_matches_cpu() {
    let Some(gpu) = gpu() else { return };
    let device = &gpu.device;
    let mesh = BaseMesh::octahedron();
    let d0 = mesh.depth();

    // Every base triangle at every depth the u64 allows, with pseudo-random paths.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut heap_ids = Vec::new();
    for i in 0..mesh.triangles.len() as u32 {
        for depth in 0..=63 - d0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let path = if depth == 0 { 0 } else { state & (u64::MAX >> (64 - depth)) };
            heap_ids.push(mesh.root_heap_id(i) << depth | path);
        }
    }
    assert!(heap_ids.iter().any(|h| h >> 63 == 1), "covers the full 64 bits");

    use wgpu::util::DeviceExt;
    let ids: Vec<[u32; 2]> = heap_ids.iter().map(|h| [*h as u32, (h >> 32) as u32]).collect();
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    use wgpu::BufferUsages as U;
    let ids_buffer = init(bytemuck::cast_slice(&ids), U::STORAGE);
    let base_buffer = init(bytemuck::cast_slice(&mesh.triangles), U::STORAGE);
    let out = init(&vec![0; heap_ids.len() * size_of::<UvTriangle>()], U::STORAGE | U::COPY_SRC);
    let out_base = init(&vec![0; heap_ids.len() * 4], U::STORAGE | U::COPY_SRC);

    let layout = gpu::bind_group_layout(
        device,
        "TestDecode",
        &[
            (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(true)),
            (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(true)),
            (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)),
            (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)),
        ],
    );
    let defines = format!("const BISECTOR_BASE_DEPTH: u32 = {d0}u;");
    let module = gpu::create_checked_shader(device, "test-decode", || {
        gpu::create_shader(device, "test-decode", &[SHADER_BISECTOR, SHADER_TEST_DECODE], &defines)
    });
    let pipeline = gpu::compute_pipeline(device, "TestDecode", &layout, &module, "decode");
    let bind_group = gpu::bind_group(
        device,
        "TestDecode",
        &layout,
        &[
            ids_buffer.as_entire_binding(),
            base_buffer.as_entire_binding(),
            out.as_entire_binding(),
            out_base.as_entire_binding(),
        ],
    );
    gpu.submit(|encoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((heap_ids.len() as u32).div_ceil(64), 1, 1);
    });

    let raw = gpu.read_u32(&out);
    let triangles: &[UvTriangle] = bytemuck::cast_slice(&raw);
    let bases = gpu.read_u32(&out_base);
    for (k, &heap_id) in heap_ids.iter().enumerate() {
        let base = (heap_id >> (63 - heap_id.leading_zeros() - d0)) - (1 << d0);
        assert_eq!(bases[k] as u64, base, "base of heap ID {heap_id:#x}");
        let expected = decode_triangle(&mesh.triangles[base as usize], d0, heap_id);
        let got = triangles[k].v.map(uv64);
        // f32 rounding only: the error must not grow with the depth.
        for v in 0..3 {
            assert!(close(got[v], expected[v], 1e-6), "heap ID {heap_id:#x}: {got:?} vs {expected:?}");
        }
    }
}

#[test]
fn pool_starts_with_the_base_mesh() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 10, &mesh);
    gpu.reduce_and_update(pool.cbt());

    assert_eq!(gpu.read_u32(pool.cbt().heap())[1], 8, "8 allocated slots");
    let slots = gpu.read_u32(pool.cbt().slots());
    assert_eq!(slots[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(slots[8], 8, "free list starts after the base mesh");
    let allocator = gpu.read_u32(pool.cbt().allocator());
    assert_eq!(allocator[2], 8, "active count");

    let raw = gpu.read_u32(pool.bisectors());
    let bisectors: &[Bisector] = bytemuck::cast_slice(&raw);
    for (i, b) in bisectors[..8].iter().enumerate() {
        let n = mesh.neighbors[i];
        assert_eq!(b.heap_id(), 8 + i as u64);
        assert_eq!((b.next, b.prev, b.twin, b.flags), (n.next, n.prev, n.twin, 0));
    }
    assert!(pool.memory_size() > 0);
}

// ---------------------------------------------------------------------------- Split

struct PoolState {
    active: Vec<u32>,
    bisectors: Vec<Bisector>,
}

fn read_pool(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool) -> PoolState {
    let capacity = pool.cbt().capacity() as usize;
    let heap = gpu.read_u32(pool.cbt().heap());
    let active: Vec<u32> = (0..capacity as u32).filter(|&s| heap[capacity + s as usize] == 1).collect();
    assert_eq!(heap[1] as usize, active.len(), "root count after the round's reduction");
    let raw = gpu.read_u32(pool.bisectors());
    PoolState { active, bisectors: bytemuck::cast_slice(&raw).to_vec() }
}

/// Checks that the active bisectors form a conforming triangulation of the octahedron.
fn check_conforming(mesh: &BaseMesh, state: &PoolState) {
    let d0 = mesh.depth();
    let is_active = |s: u32| state.active.binary_search(&s).is_ok();
    let frame = |s: u32| {
        let heap_id = state.bisectors[s as usize].heap_id();
        let base = (heap_id >> (63 - heap_id.leading_zeros() - d0)) - (1 << d0);
        decode_bisection_frame(&mesh.triangles[base as usize], d0, heap_id)
    };
    let segment = |t: [[f64; 2]; 3], edge: usize| {
        let (a, b) = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])][edge];
        (octahedron_position(a), octahedron_position(b))
    };
    let same = |p: [f64; 3], q: [f64; 3]| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-12);

    let mut heap_ids: Vec<u64> = state.active.iter().map(|&s| state.bisectors[s as usize].heap_id()).collect();
    heap_ids.sort_unstable();
    heap_ids.dedup();
    assert_eq!(heap_ids.len(), state.active.len(), "heap IDs are unique");

    let mut total_area = 0.0;
    for &slot in &state.active {
        let b = state.bisectors[slot as usize];
        let heap_id = b.heap_id();
        let base = (heap_id >> (63 - heap_id.leading_zeros() - d0)) - (1 << d0);
        let t = decode_triangle(&mesh.triangles[base as usize], d0, heap_id);
        let area = signed_area2(&t) / 2.0;
        assert!(area > 0.0, "slot {slot} (heap ID {heap_id}) keeps the counter-clockwise winding");
        total_area += area;

        let own = frame(slot);
        for (edge, &n) in [b.prev, b.next, b.twin].iter().enumerate() {
            assert!(n != BISECTOR_NONE && is_active(n), "slot {slot}: neighbor {n} must be an active bisector");
            let nb = state.bisectors[n as usize];
            let back: Vec<usize> =
                [nb.prev, nb.next, nb.twin].iter().enumerate().filter(|(_, k)| **k == slot).map(|(e, _)| e).collect();
            assert_eq!(back.len(), 1, "slot {n} must point back to slot {slot} exactly once");
            let (a, b) = segment(own, edge);
            let (c, d) = segment(frame(n), back[0]);
            assert!(
                (same(a, c) && same(b, d)) || (same(a, d) && same(b, c)),
                "slots {slot} and {n} must share a whole edge (no T-junction)"
            );
        }
    }
    assert!((total_area - 1.0).abs() < 1e-9, "the bisectors tile the UV square: {total_area}");
}

/// Replaces the commands: `bits` on each `(slot, bits)`, 0 elsewhere.
fn request(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool, requests: impl IntoIterator<Item = (u32, u32)>) {
    let mut commands = vec![0u32; pool.cbt().capacity() as usize];
    for (s, bits) in requests {
        commands[s as usize] |= bits;
    }
    gpu.queue.write_buffer(pool.commands(), 0, bytemuck::cast_slice(&commands));
}

/// Replaces the commands: BISECTOR_REQUEST_SPLIT on `requests`, 0 elsewhere.
fn request_splits(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool, requests: &[u32]) {
    request(gpu, pool, requests.iter().map(|&s| (s, BISECTOR_REQUEST_SPLIT)));
}

fn merge_round(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool) {
    gpu.submit(|encoder| {
        pool.encode_merge_round(&mut encoder.begin_compute_pass(&Default::default()));
        pool.cbt().encode_update(&mut encoder.begin_compute_pass(&Default::default()));
    });
}

/// The active bisectors are exactly the base mesh (whatever their slots).
fn assert_is_base_mesh(mesh: &BaseMesh, state: &PoolState) {
    assert_eq!(state.active.len(), mesh.triangles.len());
    let heap_id = |s: u32| state.bisectors[s as usize].heap_id();
    for &slot in &state.active {
        let b = state.bisectors[slot as usize];
        let i = (b.heap_id() - (1 << mesh.depth())) as usize;
        let n = mesh.neighbors[i];
        let root = |k: u32| mesh.root_heap_id(k);
        assert_eq!(
            (heap_id(b.next), heap_id(b.prev), heap_id(b.twin)),
            (root(n.next), root(n.prev), root(n.twin)),
            "base triangle {i}"
        );
    }
}

fn split_rounds(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool, rounds: u32) {
    gpu.submit(|encoder| {
        for _ in 0..rounds {
            pool.encode_split_round(&mut encoder.begin_compute_pass(&Default::default()));
            pool.cbt().encode_update(&mut encoder.begin_compute_pass(&Default::default()));
        }
    });
}

#[test]
fn split_one_face_splits_its_diamond() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 8, &mesh);
    request_splits(&gpu, &pool, &[0]);
    split_rounds(&gpu, &pool, 1);
    let state = read_pool(&gpu, &pool);
    // Face 0 and its twin, face 4, are each replaced by 2 children.
    assert_eq!(state.active.len(), 10);
    assert!(!state.active.contains(&0) && !state.active.contains(&4));
    check_conforming(&mesh, &state);
}

/// Random requests, including on bisectors whose twin is coarser: the requests propagate down
/// the chain of twins, one level per round, until every requested bisector is split.
#[test]
fn random_splits_stay_conforming() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    // Large enough to never fill: a failed reservation would legitimately skip splits.
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 16, &mesh);
    let mut rng = 0x2545_F491u32;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let mut state = read_pool(&gpu, &pool);
    for iteration in 0..24 {
        let percent = if iteration < 6 { 60 } else { 8 };
        let requests: Vec<u32> = state.active.iter().copied().filter(|_| random() % 100 < percent).collect();
        let requested_ids: Vec<u64> = requests.iter().map(|&s| state.bisectors[s as usize].heap_id()).collect();
        request_splits(&gpu, &pool, &requests);
        // Chains are at most as long as the depth: enough rounds to resolve them all.
        split_rounds(&gpu, &pool, 2 * 24);
        let previous = state.active.len();
        state = read_pool(&gpu, &pool);
        check_conforming(&mesh, &state);
        assert!(state.active.len() >= previous + requests.len(), "iteration {iteration}: every split adds a bisector");
        // Every requested bisector was split: its heap ID is gone (slots may be reused).
        let ids: std::collections::HashSet<u64> =
            state.active.iter().map(|&s| state.bisectors[s as usize].heap_id()).collect();
        let missing: Vec<&u64> = requested_ids.iter().filter(|h| ids.contains(h)).collect();
        let allocator = gpu.read_u32(pool.cbt().allocator());
        assert!(
            missing.is_empty(),
            "iteration {iteration}: requested splits missing {missing:?} ({} active, {} requested, free {})",
            state.active.len(),
            requests.len(),
            allocator[1] as i32
        );
    }
    assert!(state.active.len() > 2000, "{} bisectors", state.active.len());
}

/// When the pool is full the reservation fails: splits stop, nothing is over-allocated and the
/// triangulation stays conforming.
#[test]
fn split_stops_when_pool_is_full() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 7, &mesh);
    let mut state = read_pool(&gpu, &pool);
    for _ in 0..12 {
        request_splits(&gpu, &pool, &state.active);
        split_rounds(&gpu, &pool, 4);
        state = read_pool(&gpu, &pool);
        check_conforming(&mesh, &state);
        let allocator = gpu.read_u32(pool.cbt().allocator());
        assert_eq!(allocator[2] as usize, state.active.len());
        assert!(allocator[1] as i32 >= 0);
    }
    assert!(state.active.len() > 120 && state.active.len() <= 128, "{} bisectors", state.active.len());
}

/// A bisector whose twin is coarser forwards its request: the twin's diamond splits in the
/// first round, the requester in the second.
#[test]
fn split_propagates_to_coarser_twin() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 8, &mesh);
    request_splits(&gpu, &pool, &[0]);
    split_rounds(&gpu, &pool, 1);
    let state = read_pool(&gpu, &pool);
    // Child 0 of face 0 (heap ID 2 * 8): its longest edge is face 0's prev edge, shared with face 1.
    let child = *state.active.iter().find(|&&s| state.bisectors[s as usize].heap_id() == 16).unwrap();
    assert_eq!(state.bisectors[child as usize].twin, 1);
    assert_ne!(state.bisectors[1].twin, child, "face 1 is coarser: no diamond");

    request_splits(&gpu, &pool, &[child]);
    split_rounds(&gpu, &pool, 1);
    let state = read_pool(&gpu, &pool);
    check_conforming(&mesh, &state);
    let heap_ids: Vec<u64> = state.active.iter().map(|&s| state.bisectors[s as usize].heap_id()).collect();
    assert!(heap_ids.contains(&16), "the requester waits");
    assert!(!heap_ids.contains(&9) && !heap_ids.contains(&13), "faces 1 and 5 split first");
    assert_eq!(state.active.len(), 12);

    // The commands are kept between rounds: the request is still there.
    split_rounds(&gpu, &pool, 1);
    let state = read_pool(&gpu, &pool);
    check_conforming(&mesh, &state);
    assert!(!state.active.iter().any(|&s| state.bisectors[s as usize].heap_id() == 16));
    assert_eq!(state.active.len(), 14);
}

// ---------------------------------------------------------------------------- Merge

fn split_face_0(gpu: &crate::test_gpu::Gpu, pool: &BisectorPool) -> PoolState {
    request_splits(gpu, pool, &[0]);
    split_rounds(gpu, pool, 1);
    let state = read_pool(gpu, pool);
    assert_eq!(state.active.len(), 10);
    state
}

#[test]
fn merge_restores_the_split_diamond() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 8, &mesh);
    let state = split_face_0(&gpu, &pool);
    let children: Vec<u32> = state.active.iter().copied().filter(|&s| s >= 8).collect();
    assert_eq!(children.len(), 4);
    request(&gpu, &pool, children.iter().map(|&s| (s, BISECTOR_REQUEST_MERGE)));
    merge_round(&gpu, &pool);
    let state = read_pool(&gpu, &pool);
    check_conforming(&mesh, &state);
    assert_is_base_mesh(&mesh, &state);
    let allocator = gpu.read_u32(pool.cbt().allocator());
    assert_eq!((allocator[1], allocator[2]), (256 - 8, 8), "released slots are free again after the update");
}

#[test]
fn merge_needs_the_whole_group() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 8, &mesh);
    let state = split_face_0(&gpu, &pool);
    let children: Vec<u32> = state.active.iter().copied().filter(|&s| s >= 8).collect();
    for skipped in 0..4 {
        let requests = children.iter().enumerate().filter(|(k, _)| *k != skipped).map(|(_, &s)| (s, BISECTOR_REQUEST_MERGE));
        request(&gpu, &pool, requests);
        merge_round(&gpu, &pool);
        assert_eq!(read_pool(&gpu, &pool).active.len(), 10, "3 of 4 children must not merge");
    }
}

/// A merge whose restored parent would have to split again (an outer neighbor requests a
/// split) is skipped.
#[test]
fn merge_is_blocked_by_a_split_request() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 8, &mesh);
    let state = split_face_0(&gpu, &pool);
    let children: Vec<u32> = state.active.iter().copied().filter(|&s| s >= 8).collect();
    // Face 1 is across the longest edge of face 0's first child.
    let requests = children.iter().map(|&s| (s, BISECTOR_REQUEST_MERGE)).chain([(1, BISECTOR_REQUEST_SPLIT)]);
    request(&gpu, &pool, requests);
    merge_round(&gpu, &pool);
    let state = read_pool(&gpu, &pool);
    assert_eq!(state.active.len(), 10);
    check_conforming(&mesh, &state);
}

/// Random splits and merges: conforming at every step, and merging everything gives back the
/// base mesh.
#[test]
fn random_split_and_merge_stay_conforming() {
    let Some(gpu) = gpu() else { return };
    let mesh = BaseMesh::octahedron();
    let pool = BisectorPool::new(&gpu.device, &gpu.queue, "test", 16, &mesh);
    let mut rng = 0x1F12_3BB5u32;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let mut state = read_pool(&gpu, &pool);
    let mut merged_any = false;
    for iteration in 0..30 {
        let split_percent = if iteration < 8 { 50 } else { 10 };
        let requests: Vec<u32> = state.active.iter().copied().filter(|_| random() % 100 < split_percent).collect();
        request_splits(&gpu, &pool, &requests);
        split_rounds(&gpu, &pool, 4);
        state = read_pool(&gpu, &pool);
        check_conforming(&mesh, &state);

        // Merge requests on most bisectors, a few split requests to block some of them.
        let before = state.active.len();
        request(
            &gpu,
            &pool,
            state.active.iter().map(|&s| match random() % 100 {
                0..=4 => (s, BISECTOR_REQUEST_SPLIT),
                5..=29 => (s, 0),
                _ => (s, BISECTOR_REQUEST_MERGE),
            }),
        );
        merge_round(&gpu, &pool);
        state = read_pool(&gpu, &pool);
        check_conforming(&mesh, &state);
        assert!(state.active.len() <= before && (before - state.active.len()) % 2 == 0, "a merge removes 2 bisectors");
        merged_any |= state.active.len() < before;
    }
    assert!(merged_any);

    // Merge everything: one level per round.
    for _ in 0..64 {
        request(&gpu, &pool, state.active.iter().map(|&s| (s, BISECTOR_REQUEST_MERGE)));
        merge_round(&gpu, &pool);
        state = read_pool(&gpu, &pool);
        check_conforming(&mesh, &state);
        if state.active.len() == 8 {
            break;
        }
    }
    assert_is_base_mesh(&mesh, &state);
}
