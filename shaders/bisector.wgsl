// Bisectors (CBT 2024): the triangles of a longest edge bisection of an arbitrary base mesh,
// stored in a memory pool managed by a CBT (one bisector per CBT slot).
// Requires: BISECTOR_BASE_DEPTH (injected by `BisectorPool::defines()` on the Rust side).
//
// Heap ID (u64, stored as vec2<u32>(low, high)): the root bisector of base triangle i has
// heap ID 2^BISECTOR_BASE_DEPTH + i, where BISECTOR_BASE_DEPTH = ceil(log2(base triangle count)).
// Splitting a bisector of heap ID h gives the children 2h (bit 0) and 2h + 1 (bit 1). So the
// bits below the leading BISECTOR_BASE_DEPTH + 1 ones are the bisection path from the base
// triangle, most significant first, and 64 bits allow 63 - BISECTOR_BASE_DEPTH subdivisions.
//
// Triangle convention (same as leb.wgsl): (v0, v1, v2) with the longest edge v2 -> v0, so v1
// is the apex. Splitting a triangle gives
//   bit 0: (v0, m, v1)      bit 1: (v1, m, v2)      with m = (v0 + v2) / 2
// Every split mirrors the orientation, so decoded triangles of odd relative depth are
// returned with v0 and v2 swapped: all bisectors keep the base mesh winding.
//
// Neighbors, as slot indices (BISECTOR_NONE on a boundary), across the edges of the triangle
// *before* that winding fix-up:
//   prev: edge (v0, v1)      next: edge (v1, v2)      twin: edge (v2, v0), the longest edge

const BISECTOR_NONE: u32 = 0xFFFFFFFFu;

// Per-slot command bits (`BisectorPool::commands`, bisector_split.wgsl).
// The classification asks for a split.
const BISECTOR_REQUEST_SPLIT: u32 = 1u;
// Split in the current round (set for both halves of a diamond).
const BISECTOR_SPLIT: u32 = 2u;
// The classification asks for a merge (bisector_merge.wgsl).
const BISECTOR_REQUEST_MERGE: u32 = 4u;
// Merged in the current round (set on every member of the merge group).
const BISECTOR_MERGE: u32 = 8u;
// Merged member whose parent is restored in its sibling's slot (the c1 children).
const BISECTOR_MERGE_TO_SIBLING: u32 = 16u;

struct Bisector {
    heap_id: vec2<u32>,
    next: u32,
    prev: u32,
    twin: u32,
    flags: u32,
};

// A triangle in the 2D parameter space of the base mesh (here the octahedral map UV square).
struct UvTriangle {
    v0: vec2<f32>,
    v1: vec2<f32>,
    v2: vec2<f32>,
};

// ---------------------------------------------------------------- 64-bit heap ID helpers

// Index of the leading one (the depth of the heap ID in the full binary tree).
fn heap_id_msb(heap_id: vec2<u32>) -> u32 {
    if (heap_id.y != 0u) {
        return 32u + firstLeadingBit(heap_id.y);
    }
    return firstLeadingBit(heap_id.x);
}

fn heap_id_bit(heap_id: vec2<u32>, bit: u32) -> u32 {
    if (bit >= 32u) {
        return (heap_id.y >> (bit - 32u)) & 1u;
    }
    return (heap_id.x >> bit) & 1u;
}

// 2 * heap_id (the heap ID of the first child).
fn heap_id_shift_left(heap_id: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(heap_id.x << 1u, (heap_id.y << 1u) | (heap_id.x >> 31u));
}

fn heap_id_shift_right(heap_id: vec2<u32>, count: u32) -> vec2<u32> {
    if (count == 0u) {
        return heap_id;
    }
    if (count >= 32u) {
        return vec2<u32>(heap_id.y >> (count - 32u), 0u);
    }
    return vec2<u32>((heap_id.x >> count) | (heap_id.y << (32u - count)), heap_id.y >> count);
}

// ---------------------------------------------------------------- Bisector decoding

// Number of bisections between the base triangle and this bisector.
fn bisector_depth(heap_id: vec2<u32>) -> u32 {
    return heap_id_msb(heap_id) - BISECTOR_BASE_DEPTH;
}

// Index of the base triangle the bisector descends from.
fn bisector_base_index(heap_id: vec2<u32>) -> u32 {
    let root = heap_id_shift_right(heap_id, bisector_depth(heap_id));
    return root.x - (1u << BISECTOR_BASE_DEPTH);
}

// Vertices of the bisector, from those of its base triangle. The bisection path is applied
// from the base triangle down, so the error does not grow with the depth beyond f32 rounding.
fn bisector_decode_triangle(heap_id: vec2<u32>, base: UvTriangle) -> UvTriangle {
    let depth = bisector_depth(heap_id);
    var v0 = base.v0;
    var v1 = base.v1;
    var v2 = base.v2;
    for (var i = i32(depth) - 1; i >= 0; i--) {
        let m = 0.5 * (v0 + v2);
        if (heap_id_bit(heap_id, u32(i)) == 0u) {
            v2 = v1;
            v1 = m;
        } else {
            v0 = v1;
            v1 = m;
        }
    }
    if ((depth & 1u) == 1u) {
        return UvTriangle(v2, v1, v0);
    }
    return UvTriangle(v0, v1, v2);
}
