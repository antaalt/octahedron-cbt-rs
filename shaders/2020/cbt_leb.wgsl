// CBT 2020 tessellation helpers ("Concurrent Binary Trees (with application to longest edge
// bisection)"): the CBT *is* the triangulation, a triangle is a heap index of the tree.
// Requires: cbt.wgsl

const DISPATCHER_THREAD_COUNT: u32 = 32u;

// Get depth from a heap index
fn decode_cbt_depth(heap_index: u32) -> u32 {
    return firstLeadingBit(heap_index);
}

// Heap index of the n-th leaf *triangle*: descends while the node holds more than one leaf,
// so it stops on the node of the triangle, not on the bitfield level.
fn decode_cbt_heap_index(leaf_index_in: u32) -> u32 {
    var leaf_index = leaf_index_in;
    var heap_index = 1u; // Root node
    while (heap_read(heap_index) > 1u) {
        let left_count = heap_read(2u * heap_index);
        if (leaf_index < left_count) {
            heap_index = 2u * heap_index; // left child
        } else {
            leaf_index = leaf_index - left_count;
            heap_index = 2u * heap_index + 1u; // right child
        }
    }
    return heap_index;
}
