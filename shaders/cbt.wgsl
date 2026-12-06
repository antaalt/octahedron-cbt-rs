// Every module including this file must define `fn heap_read(index: u32) -> u32`
// (plain load or atomicLoad depending on how the heap is bound).

struct CbtUniformBuffer {
    view_projection: mat4x4<f32>,
    width: u32,
    height: u32,
    pixel_per_triangle: f32,
    max_depth: u32,
};

const DISPATCHER_THREAD_COUNT: u32 = 32u;

// Get depth from a heap index
fn decode_cbt_depth(heap_index: u32) -> u32 {
    return firstLeadingBit(heap_index);
}

// Get heap offset value for a given depth.
fn get_heap_offset(depth: u32) -> u32 {
    return 1u << depth;
}

// Binary search of the heap index of the n-th leaf.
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
