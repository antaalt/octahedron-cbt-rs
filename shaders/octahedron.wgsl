// Requires: common.wgsl, leb.wgsl

const OCT_DEBUG_FACE_ID: u32 = 1u;
const OCT_DEBUG_BARYCENTRIC: u32 = 2u;
const OCT_DEBUG_LEAF_INDEX: u32 = 3u;
const OCT_DEBUG_HEAP_INDEX: u32 = 4u;
const OCT_DEBUG_DEPTH: u32 = 5u;
const OCT_DEBUG_CHECKER: u32 = 6u;
const OCT_DEBUG_DENSITY: u32 = 7u;

// OctUniformBuffer::tessellation (`Tessellation::shader_value` on the Rust side).
const TESSELLATION_LEB_2020: u32 = 0u;
const TESSELLATION_BISECTOR_2024: u32 = 1u;

struct OctUniformBuffer {
    debug_mode: u32,
    tessellation: u32,
    _pad1: u32,
    _pad2: u32,
};

// Range of displacement
const PLANET_DISPLACEMENT_RANGE: f32 = 300.0; // meters

const S_MODEL: mat4x4<f32> = mat4x4<f32>(
    vec4<f32>(PLANET_RADIUS, 0.0, 0.0, 0.0),
    vec4<f32>(0.0, PLANET_RADIUS, 0.0, 0.0),
    vec4<f32>(0.0, 0.0, PLANET_RADIUS, 0.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
);

// https://gpuopen.com/learn/fetching-from-cubes-and-octahedrons/
// This compute the cbt pos in range [-1, 1]
fn compute_cbt_pos_from_octahedron_pos(n_in: vec3<f32>) -> vec2<f32> {
    let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
    // unfold if on other half in Z
    var tx = 1.0 - abs(n.y);
    if (n.x < 0.0) { tx = -tx; }
    var ty = 1.0 - abs(n.x);
    if (n.y < 0.0) { ty = -ty; }
    if (n.z <= 0.0) {
        return vec2<f32>(tx, ty);
    }
    return n.xy;
}

fn compute_octahedron_pos_from_cbt_uv(uv: vec2<f32>) -> vec3<f32> {
    // Unpack the 0...1 range to the -1...1 unit square.
    var position = vec3<f32>(2.0 * (uv - 0.5), 0.0);

    // "Lift" the middle of the square to +1 z, and let it fall off linearly
    // to z = 0 along the Manhattan metric diamond (absolute.x + absolute.y == 1),
    // and to z = -1 at the corners where position.x and .y are both = +-1.
    let absolute = abs(position.xy);
    position.z = 1.0 - absolute.x - absolute.y;

    // "Tuck in" the corners by reflecting the xy position along the line y = 1 - x
    // (in quadrant 1), and its mirrored image in the other quadrants.
    if (position.z < 0.0) {
        let xy = sign(position.xy) * vec2<f32>(1.0 - absolute.y, 1.0 - absolute.x);
        position.x = xy.x;
        position.y = xy.y;
    }
    return position;
}

fn spherify(oct_position: vec3<f32>) -> vec3<f32> {
    return normalize(oct_position);
}

fn unspherify(sphere_position: vec3<f32>) -> vec3<f32> {
    return sphere_position / (abs(sphere_position.x) + abs(sphere_position.y) + abs(sphere_position.z));
}

// Elevated: https://www.shadertoy.com/view/MdX3Rr
// value noise, and its analytical derivatives
fn noise_hash(p: vec2<f32>) -> f32 {
    return fract(1e4 * sin(17.0 * p.x + p.y * 0.1) * (0.1 + abs(sin(p.y * 13.0 + p.x))));
}

fn noised(x: vec2<f32>) -> vec3<f32> {
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);

    let p = floor(x);
    let a = noise_hash((p + vec2<f32>(0.5, 0.5)) / 256.0);
    let b = noise_hash((p + vec2<f32>(1.5, 0.5)) / 256.0);
    let c = noise_hash((p + vec2<f32>(0.5, 1.5)) / 256.0);
    let d = noise_hash((p + vec2<f32>(1.5, 1.5)) / 256.0);

    return vec3<f32>(
        a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y,
        du * (vec2<f32>(b - a, c - a) + (a - b - c + d) * u.yx),
    );
}

const M2: mat2x2<f32> = mat2x2<f32>(vec2<f32>(0.8, -0.6), vec2<f32>(0.6, 0.8));

fn get_oct_terrain_height(uv_in: vec2<f32>, resolution: u32) -> f32 {
    // BEGIN dirty hack to wrap UV around octahedron and limit bad wrapping on edges.
    let uv = abs(uv_in * 2.0 - 1.0);
    // END
    var p = uv * 10.0;
    var a = 0.0;
    var b = 1.0;
    var d = vec2<f32>(0.0);
    // The number or iterations induce the details.
    for (var i = 0u; i < resolution; i++) {
        let n = noised(p);
        d += n.yz;
        a += b * n.x / (1.0 + dot(d, d));
        b *= 0.5;
        p = M2 * p * 2.0;
    }
    return a * PLANET_DISPLACEMENT_RANGE;
}
fn get_oct_terrain_height_high(uv: vec2<f32>) -> f32 { return get_oct_terrain_height(uv, 12u); }
fn get_oct_terrain_height_medium(uv: vec2<f32>) -> f32 { return get_oct_terrain_height(uv, 10u); }
fn get_oct_terrain_height_low(uv: vec2<f32>) -> f32 { return get_oct_terrain_height(uv, 7u); }

// Unit-sphere position (displacement rescaled by planet radius later through S_MODEL).
fn get_world_pos(cbt_uv: vec2<f32>) -> vec3<f32> {
    let world_pos = spherify(compute_octahedron_pos_from_cbt_uv(cbt_uv));
    let disp = get_oct_terrain_height_high(cbt_uv) / PLANET_RADIUS;
    return world_pos + normalize(world_pos) * disp;
}

fn is_triangle_front_facing(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>) -> bool {
    let val = (p1.y - p0.y) * (p2.x - p1.x) - (p1.x - p0.x) * (p2.y - p1.y);
    // val == 0: colinear, val < 0 : ccw, val > 0 : cw
    return val < 0.0;
}

fn is_triangle_in_frustum(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>) -> bool {
    let edge = 1.0;
    return (abs(p0.x) < edge || abs(p0.y) < edge)
        || (abs(p1.x) < edge || abs(p1.y) < edge)
        || (abs(p2.x) < edge || abs(p2.y) < edge);
}

fn compute_cbt_triangle_area_on_screen(heap_index: u32, mvp: mat4x4<f32>) -> f32 {
    let t = decode_leb_triangle(heap_index);
    let p0 = vec2<f32>(t[0][0], t[1][0]);
    let p1 = vec2<f32>(t[0][1], t[1][1]);
    let p2 = vec2<f32>(t[0][2], t[1][2]);
    return triangle_area_on_screen(p0, p1, p2, mvp);
}

// Screen area (in NDC units) of a triangle given in octahedral map UV space, 0 if back
// facing or out of the frustum.
fn triangle_area_on_screen(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, mvp: mat4x4<f32>) -> f32 {
    let p0_proj = mvp * vec4<f32>(get_world_pos(p0), 1.0);
    let p1_proj = mvp * vec4<f32>(get_world_pos(p1), 1.0);
    let p2_proj = mvp * vec4<f32>(get_world_pos(p2), 1.0);
    // Convert to normalized device coordinates
    let p0_ndc = p0_proj.xy / p0_proj.w;
    let p1_ndc = p1_proj.xy / p1_proj.w;
    let p2_ndc = p2_proj.xy / p2_proj.w;

    if (is_triangle_front_facing(p0_ndc, p1_ndc, p2_ndc) && is_triangle_in_frustum(p0_ndc, p1_ndc, p2_ndc)) {
        return 0.5 * abs(wedge(p1_ndc - p0_ndc, p2_ndc - p0_ndc));
    }
    // Discard triangle
    return 0.0;
}
