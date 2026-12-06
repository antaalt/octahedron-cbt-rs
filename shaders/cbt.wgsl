// Concurrent binary tree (CBT) library.
//
// The including module must define:
//   const CBT_DEPTH: u32                      (injected by `Cbt::defines()` on the Rust side)
//   fn heap_read(index: u32) -> u32           (plain load or atomicLoad, depending on the binding)
//
// Layout: a binary heap of 2^(CBT_DEPTH + 1) u32, index 0 unused, root at 1, children of k at
// 2k and 2k + 1. The deepest level, [2^D, 2^(D+1)), is the bitfield: one leaf per slot,
// leaf of slot s = 2^D + s. Every other node holds the number of set leaves below it; they
// are only updated by the sum reduction (cbt_reduction.wgsl), so between two reductions they
// describe the bitfield as it was at the last reduction.
//
// CBT 2024 (Benyoub & Dupuy, "Concurrent Binary Trees for Large-Scale Game Components") uses
// the CBT as a memory pool manager: the i-th leaf says whether the i-th block of a pool of
// 2^D fixed-size blocks is allocated (1) or free (0).

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

// Allocator state, reset after each reduction by `cbt_reset_allocator` (cbt_update.wgsl).
struct CbtAllocator {
    // Number of slots handed out since the reset (index into the cached free list).
    cursor: atomic<u32>,
    // Free slots not reserved yet. Signed: a failed reservation briefly drives it negative.
    free: atomic<i32>,
    // Number of allocated slots at the last reduction (= root of the tree).
    active_count: u32,
    _pad: u32,
};

const CBT_MAX_WORKGROUPS_PER_DIMENSION: u32 = 65535u;
// Workgroup size of the kernels dispatched with `Cbt::active_dispatch_args` (one thread per
// active slot), `cbt::ACTIVE_GROUP_SIZE` on the Rust side.
const CBT_ACTIVE_GROUP_SIZE: u32 = 64u;

// Number of slots (leaves) of the tree.
fn cbt_capacity() -> u32 {
    return 1u << CBT_DEPTH;
}

// Heap index of the first node of a given depth.
fn cbt_heap_offset(depth: u32) -> u32 {
    return 1u << depth;
}

// Heap index of the leaf (bit) of a slot.
fn cbt_leaf_heap_index(slot: u32) -> u32 {
    return cbt_capacity() + slot;
}

// Number of set bits (allocated slots) at the last reduction.
fn cbt_bit_count() -> u32 {
    return heap_read(1u);
}

// Slot of the index-th set bit (paper: OneToBitID). Requires index < cbt_bit_count().
// Reads the leaves: must not run in a dispatch that writes bits (see cbt_allocator.wgsl).
fn cbt_decode_bit(index: u32) -> u32 {
    var bit_id = 1u;
    var remaining = index;
    for (var depth = 0u; depth < CBT_DEPTH; depth++) {
        bit_id = 2u * bit_id; // left child
        let left_count = heap_read(bit_id);
        if (remaining >= left_count) {
            remaining -= left_count;
            bit_id += 1u; // right child
        }
    }
    return bit_id - cbt_capacity();
}

// Slot of the index-th zero bit (paper: ZeroToBitID).
// Requires index < cbt_capacity() - cbt_bit_count(). Same restriction as cbt_decode_bit.
fn cbt_decode_bit_complement(index: u32) -> u32 {
    var bit_id = 1u;
    var remaining = index;
    var child_capacity = 1u << (CBT_DEPTH - 1u); // leaves under a child of the current node
    for (var depth = 0u; depth < CBT_DEPTH; depth++) {
        bit_id = 2u * bit_id; // left child
        let left_zero_count = child_capacity - heap_read(bit_id);
        if (remaining >= left_zero_count) {
            remaining -= left_zero_count;
            bit_id += 1u; // right child
        }
        child_capacity = child_capacity >> 1u;
    }
    return bit_id - cbt_capacity();
}

// Indirect dispatch arguments running `thread_count` threads in groups of `group_size`,
// folded in 2D so no dimension exceeds the 65535 workgroups limit.
// Use `cbt_thread_index` in the dispatched kernel to recover the linear thread index.
fn cbt_dispatch_args(thread_count: u32, group_size: u32) -> DispatchIndirectArgs {
    let group_count = (thread_count + group_size - 1u) / group_size;
    let x = min(group_count, CBT_MAX_WORKGROUPS_PER_DIMENSION);
    let y = select(1u, (group_count + x - 1u) / x, x > 0u);
    return DispatchIndirectArgs(x, y, 1u);
}

// Linear thread index of a (possibly 2D folded) 1D dispatch.
fn cbt_thread_index(global_id: vec3<u32>, num_workgroups: vec3<u32>, group_size: u32) -> u32 {
    return global_id.y * num_workgroups.x * group_size + global_id.x;
}
