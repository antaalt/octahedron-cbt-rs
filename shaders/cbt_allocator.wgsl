// CBT memory pool allocator, for kernels that allocate / release pool slots.
// Requires: cbt.wgsl
//
// The including module must declare (any group / binding numbers):
//   var<storage, read_write> u_cbt_slots: array<u32>;        // `Cbt::slots()`, read only in practice
//   var<storage, read_write> u_cbt_allocator: CbtAllocator;  // `Cbt::allocator()`
//   fn heap_write(index: u32, value: u32)                    // store into `Cbt::heap()`
//
// Rules (between two `Cbt::encode_update` calls):
// - Iterate allocated slots through `cbt_active_slot`, never `cbt_decode_bit*`: those read
//   leaves that may be written concurrently.
// - `cbt_allocate` must be covered by a successful `cbt_reserve`. Allocated slots are unique
//   and come from the free list cached at the last update.
// - A released slot is only reusable after the next reduction + update.
// - The tree's inner nodes (and `cbt_bit_count`) keep their last-reduction values until the
//   next reduction: run `Cbt::encode_reduction` before relying on counts again.

// Allocated slot number `index`, for index < u_cbt_allocator.active_count.
fn cbt_active_slot(index: u32) -> u32 {
    return u_cbt_slots[index];
}

// Number of allocated slots at the last update.
fn cbt_active_count() -> u32 {
    return u_cbt_allocator.active_count;
}

// Reserves `count` slots. Returns false (and reserves nothing) if not enough slots are free.
// Like the official implementation this is conservative: concurrent failing reservations can
// make another one fail spuriously, never succeed wrongly.
fn cbt_reserve(count: u32) -> bool {
    let free_before = atomicSub(&u_cbt_allocator.free, i32(count));
    if (free_before < i32(count)) {
        atomicAdd(&u_cbt_allocator.free, i32(count));
        return false;
    }
    return true;
}

// Gives back reserved slots that won't be allocated.
fn cbt_unreserve(count: u32) {
    atomicAdd(&u_cbt_allocator.free, i32(count));
}

// Allocates one slot (sets its bit) and returns it. Must be covered by a cbt_reserve.
fn cbt_allocate() -> u32 {
    let free_index = atomicAdd(&u_cbt_allocator.cursor, 1u);
    let slot = u_cbt_slots[u_cbt_allocator.active_count + free_index];
    heap_write(cbt_leaf_heap_index(slot), 1u);
    return slot;
}

// Releases an allocated slot (clears its bit).
fn cbt_release(slot: u32) {
    heap_write(cbt_leaf_heap_index(slot), 0u);
}
