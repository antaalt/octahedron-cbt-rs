// CBT slot cache + allocator reset, run once after each sum reduction.
// Requires: cbt.wgsl
//
// The paper's "CachePointers" kernel: every decode (one-bit / zero-bit search) of the frame
// is done here, while nothing writes the bitfield. `u_slots` receives, in one 2^D array:
//   [0, active_count)          the allocated slots, in increasing order (active list)
//   [active_count, capacity)   the free slots, in increasing order (free list)
// Later kernels iterate the active list and allocate from the free list instead of decoding,
// so they can write bits concurrently.

const CBT_UPDATE_GROUP_SIZE: u32 = 256u;
// Workgroup size of the kernels dispatched with `u_active_dispatch` (one thread per active slot).
const CBT_ACTIVE_GROUP_SIZE: u32 = 64u;

@group(0) @binding(0) var<storage, read> u_heap: array<u32>;
@group(0) @binding(1) var<storage, read_write> u_slots: array<u32>;
@group(0) @binding(2) var<storage, read_write> u_allocator: CbtAllocator;
@group(0) @binding(3) var<storage, read_write> u_active_dispatch: DispatchIndirectArgs;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

// One thread per slot (capacity threads, 2D folded by the host).
@compute @workgroup_size(CBT_UPDATE_GROUP_SIZE)
fn cbt_cache_slots(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let thread = cbt_thread_index(global_id, num_workgroups, CBT_UPDATE_GROUP_SIZE);
    if (thread >= cbt_capacity()) {
        return;
    }
    let active_count = cbt_bit_count();
    if (thread < active_count) {
        u_slots[thread] = cbt_decode_bit(thread);
    } else {
        u_slots[thread] = cbt_decode_bit_complement(thread - active_count);
    }
}

// Single thread: resets the allocator and prepares the "one thread per active slot" dispatch.
@compute @workgroup_size(1)
fn cbt_reset_allocator() {
    let active_count = cbt_bit_count();
    atomicStore(&u_allocator.cursor, 0u);
    atomicStore(&u_allocator.free, i32(cbt_capacity() - active_count));
    u_allocator.active_count = active_count;
    u_active_dispatch = cbt_dispatch_args(active_count, CBT_ACTIVE_GROUP_SIZE);
}
