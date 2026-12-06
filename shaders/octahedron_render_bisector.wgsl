// CBT 2024 front end of octahedron_render.wgsl: one triangle per allocated bisector, taken
// from the slot cache of the pool (`Cbt::encode_update` must have run this frame, after the
// last reduction, so that the root count and the active list agree).
// Requires: octahedron_render.wgsl, cbt.wgsl, bisector.wgsl

@group(0) @binding(3) var<storage, read> u_heap: array<u32>;
@group(0) @binding(4) var<storage, read> u_slots: array<u32>;
@group(0) @binding(5) var<storage, read> u_bisectors: array<Bisector>;
@group(0) @binding(6) var<storage, read> u_base_mesh: array<UvTriangle>;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

@task @payload(s_payload) @workgroup_size(1)
fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
    s_payload.unused = 0u;
    return vec3<u32>(meshlet_count(cbt_bit_count()), 1u, 1u);
}

@mesh(mesh_output) @payload(s_payload) @workgroup_size(64)
fn ms_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let leaf_count = cbt_bit_count();
    if (local_id.x == 0u) {
        set_meshlet_size(group_id.x, leaf_count);
    }

    let leaf_index = group_id.x * TRIANGLE_PER_MESHLET + local_id.x;
    if (leaf_index < leaf_count) {
        let slot = u_slots[leaf_index];
        let heap_id = u_bisectors[slot].heap_id;
        let t = bisector_decode_triangle(heap_id, u_base_mesh[bisector_base_index(heap_id)]);
        let uv = array<vec2<f32>, 3>(t.v0, t.v1, t.v2);
        emit_triangle(local_id.x, uv, leaf_index, heap_id.x, bisector_depth(heap_id));
    }
}
