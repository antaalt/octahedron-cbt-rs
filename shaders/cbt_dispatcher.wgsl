// Requires: common.wgsl, cbt.wgsl
//
// Writes the indirect dispatch arguments of the split / merge pass (one thread per leaf).
// The dispatch is folded in 2D so it never exceeds the 65535 workgroups-per-dimension limit.

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65535u;

@group(0) @binding(0) var<storage, read> u_heap: array<u32>;
@group(0) @binding(1) var<storage, read_write> u_dispatch: DispatchIndirectArgs;
@group(0) @binding(2) var<storage, read_write> s_readback: ReadbackBuffer;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

@compute @workgroup_size(1)
fn cbt_dispatcher() {
    let group_count = (heap_read(1u) + DISPATCHER_THREAD_COUNT - 1u) / DISPATCHER_THREAD_COUNT;
    let x = min(group_count, MAX_WORKGROUPS_PER_DIMENSION);
    u_dispatch.x = x;
    u_dispatch.y = select(1u, (group_count + x - 1u) / x, x > 0u);
    u_dispatch.z = 1u;

    s_readback.node_count = heap_read(1u);
}
