// CBT 2024 classification: requests the split of the bisectors that cover too many pixels.
// Requires: common.wgsl, leb.wgsl, octahedron.wgsl, cbt.wgsl, cbt_leb.wgsl (CbtUniformBuffer),
// bisector.wgsl
//
// One thread per active slot (indirect dispatch from `Cbt::active_dispatch_args`), run before
// each split round: requests accumulate over the rounds of a frame (see bisector_split.wgsl).

@group(0) @binding(0) var<uniform> u_cbt: CbtUniformBuffer;
@group(0) @binding(1) var<storage, read> u_heap: array<u32>;
@group(0) @binding(2) var<storage, read> u_slots: array<u32>;
@group(0) @binding(3) var<storage, read> u_bisectors: array<Bisector>;
@group(0) @binding(4) var<storage, read> u_base_mesh: array<UvTriangle>;
@group(0) @binding(5) var<storage, read_write> u_commands: array<atomic<u32>>;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

// Area in NDC coordinates [-1.0, 1.0], so x 0.5 (same as the 2020 path).
fn ndc_area_to_pixels(area: f32) -> f32 {
    return area * f32(u_cbt.width) * f32(u_cbt.height) * 0.5;
}

fn should_split(heap_id: vec2<u32>) -> bool {
    // Same depth convention as the 2020 heap index: the octahedron faces are at depth 3, like
    // the triangles of the square of the same area.
    let depth = heap_id_msb(heap_id);
    if (depth >= min(u_cbt.max_depth, 62u)) {
        return false;
    }
    let t = bisector_decode_triangle(heap_id, u_base_mesh[bisector_base_index(heap_id)]);
    let area = triangle_area_on_screen(t.v0, t.v1, t.v2, u_cbt.view_projection * S_MODEL);
    // Split when the children would still be larger than the target.
    return ndc_area_to_pixels(area * 0.5) > u_cbt.pixel_per_triangle;
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_classify(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let thread = cbt_thread_index(global_id, num_workgroups, CBT_ACTIVE_GROUP_SIZE);
    if (thread >= cbt_bit_count()) {
        return;
    }
    let slot = u_slots[thread];
    if (should_split(u_bisectors[slot].heap_id)) {
        atomicOr(&u_commands[slot], BISECTOR_REQUEST_SPLIT);
    }
}
