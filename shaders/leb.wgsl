// Longest edge bisection: decode the transformation of the root triangle for a heap index.
// Only the "square" variant (two root triangles forming the [0,1]^2 square) is used.

fn leb_winding_matrix(mirror_bit: u32) -> mat3x3<f32> {
    let b = f32(mirror_bit);
    let c = 1.0 - b;
    return mat3x3<f32>(
        vec3<f32>(c, 0.0, b),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(b, 0.0, c),
    );
}

fn leb_splitting_matrix(split_bit: u32) -> mat3x3<f32> {
    let b = f32(split_bit & 1u);
    let c = 1.0 - b;
    return transpose(mat3x3<f32>(
        vec3<f32>(c, b, 0.0),
        vec3<f32>(0.5, 0.0, 0.5),
        vec3<f32>(0.0, c, b),
    ));
}

fn leb_square_matrix(quad_bit: u32) -> mat3x3<f32> {
    let b = f32(quad_bit);
    let c = 1.0 - b;
    return transpose(mat3x3<f32>(
        vec3<f32>(c, 0.0, b),
        vec3<f32>(b, c, b),
        vec3<f32>(b, 0.0, c),
    ));
}

fn decode_leb_transformation_matrix_square(heap_index: u32) -> mat3x3<f32> {
    let current_depth = firstLeadingBit(heap_index);
    let bit_id = u32(max(0, i32(current_depth) - 1));
    var transform = leb_square_matrix((heap_index >> bit_id) & 1u);

    for (var i_depth = i32(current_depth) - 2; i_depth >= 0; i_depth--) {
        let heap_index_at_depth = heap_index >> u32(i_depth);
        transform = leb_splitting_matrix(heap_index_at_depth & 1u) * transform;
    }

    return leb_winding_matrix((current_depth ^ 1u) & 1u) * transform;
}

// Returns the 3 vertices (in [0,1]^2 cbt UV space) of the triangle for a heap index.
fn decode_leb_triangle(heap_index: u32) -> mat2x3<f32> {
    // Root triangle, CCW
    //   ___
    //  |\  |
    //  | \ |
    //  |__\|
    let x_pos = vec3<f32>(0.0, 0.0, 1.0);
    let y_pos = vec3<f32>(1.0, 0.0, 0.0);
    return decode_leb_transformation_matrix_square(heap_index) * mat2x3<f32>(x_pos, y_pos);
}
