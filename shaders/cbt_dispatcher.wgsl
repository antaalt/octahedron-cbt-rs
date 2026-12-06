// Requires: common.wgsl, cbt.wgsl, cbt_leb.wgsl
//
// Writes the indirect dispatch arguments of the split / merge pass (one thread per leaf),
// folded in 2D so it never exceeds the 65535 workgroups-per-dimension limit.

@group(0) @binding(0) var<storage, read> u_heap: array<u32>;
@group(0) @binding(1) var<storage, read_write> u_dispatch: DispatchIndirectArgs;
@group(0) @binding(2) var<storage, read_write> s_readback: ReadbackBuffer;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

@compute @workgroup_size(1)
fn cbt_dispatcher() {
    u_dispatch = cbt_dispatch_args(cbt_bit_count(), DISPATCHER_THREAD_COUNT);
    s_readback.node_count = cbt_bit_count();
}
