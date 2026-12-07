// Requires: common.wgsl, cbt.wgsl, cbt_leb.wgsl, leb.wgsl, octahedron.wgsl
//
// `CBT_SPLIT_PASS: bool` is injected by the Rust side (true = split pass, false = merge pass),
// equivalent to the CBT_SPLIT_PASS / CBT_MERGE_PASS macros.

@group(0) @binding(0) var<storage, read_write> u_heap: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> u_cbt: CbtUniformBuffer;

fn heap_read(index: u32) -> u32 { return atomicLoad(&u_heap[index]); }

fn compute_cbt_triangle_area_on_screen(heap_index: u32, mvp: mat4x4<f32>) -> f32 {
    let t = decode_leb_triangle(heap_index);
    let p0 = vec2<f32>(t[0][0], t[1][0]);
    let p1 = vec2<f32>(t[0][1], t[1][1]);
    let p2 = vec2<f32>(t[0][2], t[1][2]);
    return triangle_area_on_screen(p0, p1, p2, mvp);
}

// Index of the leaf bit (deepest heap level) of the first leaf under `heap_id`.
fn bitfield_heap_id(heap_id: u32) -> u32 {
    let depth = firstLeadingBit(heap_id);
    return heap_id << (CBT_MAXIMUM_DEPTH - depth);
}

fn is_heap_leaf_node(heap_id: u32) -> bool {
    return heap_read(heap_id) == 1u;
}

fn split_node(heap_id: u32) {
    let right_child = heap_id * 2u + 1u;
    atomicStore(&u_heap[bitfield_heap_id(right_child)], 1u);
}

fn merge_node(heap_id: u32) {
    let sibling = heap_id | 1u;
    atomicStore(&u_heap[bitfield_heap_id(sibling)], 0u);
}

// Compute all 3 triangles that are directly neighbor of given triangle
// x: left edge neighbor, y: right edge neighbor, z: longest edge neighbor, w: node
fn leb_neighbors_square(heap_id: u32) -> vec4<u32> {
    let depth = firstLeadingBit(heap_id);
    let b0 = (heap_id >> u32(max(0, i32(depth) - 1))) & 1u;
    var n = vec4<u32>(0u, 0u, 3u - b0, 2u + b0);
    for (var bit_id = i32(depth) - 2; bit_id >= 0; bit_id--) {
        let n1 = n.x;
        let n2 = n.y;
        let n3 = n.z;
        let n4 = n.w;
        let b = (heap_id >> u32(bit_id)) & 1u;
        let b2 = select(1u, 0u, n2 == 0u);
        let b3 = select(1u, 0u, n3 == 0u);
        if (b == 1u) {
            n = vec4<u32>(2u * n3, 2u * n4, 2u * n1, 2u * n4 + 1u);
        } else {
            n = vec4<u32>(2u * n4 + 1u, 2u * n3 + b3, 2u * n2 + b2, 2u * n4);
        }
    }
    return n;
}

fn leb_split_square(heap_id_in: u32) {
    // The C++ version compared the heap index itself to the max depth (`heapID == maxDepth`);
    // compare the node depth instead so a node at the deepest level is never split.
    if (decode_cbt_depth(heap_id_in) >= CBT_MAXIMUM_DEPTH) {
        return;
    }
    let min_node_id = 1u;
    var heap_id = heap_id_in;
    split_node(heap_id);
    heap_id = leb_neighbors_square(heap_id).z;
    while (heap_id > min_node_id) {
        split_node(heap_id);
        heap_id = heap_id / 2u; // Parent node
        if (heap_id > min_node_id) {
            split_node(heap_id);
            heap_id = leb_neighbors_square(heap_id).z;
        }
    }
}

fn leb_merge_square(heap_id: u32) {
    if (decode_cbt_depth(heap_id) <= 1u) {
        return;
    }
    let sibling_heap_id = heap_id ^ 1u;
    let diamond_heap_id = leb_neighbors_square(heap_id / 2u).z; // neighbor of parent node
    let edge_neighbor_id = select(heap_id / 2u, diamond_heap_id, diamond_heap_id > 0u);
    let left_heap_id = edge_neighbor_id * 2u;
    let right_heap_id = edge_neighbor_id * 2u + 1u;
    if (is_heap_leaf_node(sibling_heap_id) && is_heap_leaf_node(left_heap_id) && is_heap_leaf_node(right_heap_id)) {
        merge_node(heap_id);
        merge_node(right_heap_id);
    }
}

fn area_to_pixel_per_triangle(area: f32) -> f32 {
    // Area in NDC coordinates [-1.0, 1.0], so x 0.5
    return area * f32(u_cbt.width) * f32(u_cbt.height) * 0.5;
}

// Approximate pixel size to have triangle resolution matching on every screen size.
fn should_split(heap_index: u32) -> bool {
    let mvp = u_cbt.view_projection * S_MODEL;
    // Get longest edge neighbor triangle
    let edge_neighbor_id_or_zero = leb_neighbors_square(heap_index).z;
    let edge_neighbor_id = select(heap_index, edge_neighbor_id_or_zero, edge_neighbor_id_or_zero > 0u);
    // Compute childrens.
    let left_edge_heap_id = edge_neighbor_id * 2u;
    let right_edge_heap_id = edge_neighbor_id * 2u + 1u;
    let left_heap_id = heap_index * 2u;
    let right_heap_id = heap_index * 2u + 1u;
    // Compute areas
    let area = compute_cbt_triangle_area_on_screen(heap_index, mvp);
    let edge_neighbor_area = compute_cbt_triangle_area_on_screen(edge_neighbor_id, mvp);
    let left_child_edge_area = compute_cbt_triangle_area_on_screen(left_edge_heap_id, mvp);
    let right_child_edge_area = compute_cbt_triangle_area_on_screen(right_edge_heap_id, mvp);
    let left_child_area = compute_cbt_triangle_area_on_screen(left_heap_id, mvp);
    let right_child_area = compute_cbt_triangle_area_on_screen(right_heap_id, mvp);
    // Sum areas
    let parent_area = area + edge_neighbor_area;
    let child_area = left_child_edge_area + right_child_edge_area + left_child_area + right_child_area;
    let average_child_area = child_area / 4.0;
    let average_parent_area = parent_area / 2.0;

    let depth = decode_cbt_depth(heap_index);
    let is_max_depth_reached = depth >= u_cbt.max_depth;
    let is_target_area_reached = area_to_pixel_per_triangle(average_child_area) > u_cbt.pixel_per_triangle
        && !(area_to_pixel_per_triangle(average_parent_area) < u_cbt.pixel_per_triangle)
        && !(average_child_area == 0.0);
    return is_target_area_reached && !is_max_depth_reached;
}

fn should_merge(heap_index: u32) -> bool {
    let mvp = u_cbt.view_projection * S_MODEL;
    let sibling_heap_id = heap_index ^ 1u;
    let parent_heap_id = heap_index / 2u;
    // Compute areas
    let area = compute_cbt_triangle_area_on_screen(heap_index, mvp);
    let sibling_area = compute_cbt_triangle_area_on_screen(sibling_heap_id, mvp);
    let parent_area = compute_cbt_triangle_area_on_screen(parent_heap_id, mvp);
    // Sum areas
    let average_child_area = (area + sibling_area) / 2.0;
    let average_parent_area = parent_area;

    let depth = decode_cbt_depth(heap_index);
    let is_min_depth_reached = depth <= 6u; // Min depth for octahedron shape.
    let is_target_area_reached = area_to_pixel_per_triangle(average_child_area) < u_cbt.pixel_per_triangle
        && !(area_to_pixel_per_triangle(average_parent_area) > u_cbt.pixel_per_triangle);
    return is_target_area_reached && !is_min_depth_reached;
}

@compute @workgroup_size(DISPATCHER_THREAD_COUNT)
fn cbt_split_and_merge(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let leaf_node_count = heap_read(1u);
    // The dispatch is folded in 2D by the dispatcher.
    let leaf_index = cbt_thread_index(global_id, num_workgroups, DISPATCHER_THREAD_COUNT);
    if (leaf_index < leaf_node_count) {
        let heap_index = decode_cbt_heap_index(leaf_index);
        if (CBT_SPLIT_PASS) {
            if (should_split(heap_index)) {
                leb_split_square(heap_index);
            }
        } else {
            if (should_merge(heap_index)) {
                leb_merge_square(heap_index);
            }
        }
    }
}
