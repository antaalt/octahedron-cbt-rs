// Requires: common.wgsl, cbt.wgsl
//
// Sum-reduces the leaf bitfield (deepest heap level) up to the root, `REDUCTION_GROUP_BIT`
// levels per dispatch. The C++ version used 1024-wide groups (push constant for the depth);
// here groups are 256 wide (WebGPU default limit) and the depth comes from a uniform with a
// dynamic offset, one slot per reduction pass.

const REDUCTION_GROUP_BIT: u32 = 8u;
const REDUCTION_GROUP_SIZE: u32 = 1u << REDUCTION_GROUP_BIT;

struct ReductionParams {
    depth: u32,
};

@group(0) @binding(0) var<storage, read_write> u_heap: array<u32>;
@group(0) @binding(1) var<uniform> u_params: ReductionParams;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

@compute @workgroup_size(REDUCTION_GROUP_SIZE)
fn cbt_heap_reduction(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let depth_to_reduce = u_params.depth; // [max_depth, 0]
    let reduce_pass_count = min(REDUCTION_GROUP_BIT, depth_to_reduce);

    for (var i_local_depth = 0u; i_local_depth < reduce_pass_count; i_local_depth++) {
        let stride = (1u << reduce_pass_count) >> i_local_depth;
        let out_depth = depth_to_reduce - 1u - i_local_depth;
        let out_local = group_id.x * stride + local_id.x;
        // Second test: don't write past the level when it is smaller than a group.
        if (local_id.x < stride && out_local < (1u << out_depth)) {
            let in_heap_offset = get_heap_offset(depth_to_reduce - i_local_depth) + group_id.x * stride * 2u;
            let out_heap_offset = get_heap_offset(out_depth) + group_id.x * stride;
            u_heap[out_heap_offset + local_id.x] =
                u_heap[in_heap_offset + local_id.x * 2u + 0u] +
                u_heap[in_heap_offset + local_id.x * 2u + 1u];
        }
        storageBarrier();
    }
}
