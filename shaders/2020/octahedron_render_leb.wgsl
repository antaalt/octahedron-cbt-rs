// CBT 2020 front end of octahedron_render.wgsl: one triangle per set bit of the CBT, decoded
// from its heap index (square longest edge bisection).
// Requires: octahedron_render.wgsl, cbt.wgsl, cbt_leb.wgsl, leb.wgsl

@group(0) @binding(3) var<storage, read> u_heap: array<u32>;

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
    // Same output along all workgroup.
    // (The C++ used the per-invocation offset here, the workgroup one is what was intended.)
    if (local_id.x == 0u) {
        set_meshlet_size(group_id.x, leaf_count);
    }

    let leaf_index = group_id.x * TRIANGLE_PER_MESHLET + local_id.x;
    if (leaf_index < leaf_count) {
        let heap_index = decode_cbt_heap_index(leaf_index);
        let t = decode_leb_triangle(heap_index);
        let uv = array<vec2<f32>, 3>(
            vec2<f32>(t[0][0], t[1][0]),
            vec2<f32>(t[0][1], t[1][1]),
            vec2<f32>(t[0][2], t[1][2]),
        );
        emit_triangle(local_id.x, uv, leaf_index, heap_index, decode_cbt_depth(heap_index));
    }
}
