// `PLANET_RADIUS` and `CBT_MAXIMUM_DEPTH` are injected by the Rust side
// (equivalent of the C++ `Macro`s passed to the shader compiler).

const M_PI: f32 = 3.14159265;

// Tessellation parameters, shared by the 2020 split / merge and the 2024 classification.
struct CbtUniformBuffer {
    view_projection: mat4x4<f32>,
    width: u32,
    height: u32,
    pixel_per_triangle: f32,
    max_depth: u32,
};

struct CameraUniformBuffer {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    view_inverse: mat4x4<f32>,
    projection_inverse: mat4x4<f32>,
};

struct ReadbackBuffer {
    node_count: u32,
};

fn get_color3(id: u32) -> vec3<f32> {
    return vec3<f32>(
        select(0.0, 1.0, (id & 1u) != 0u),
        select(0.0, 1.0, (id & 2u) != 0u),
        select(0.0, 1.0, (id & 4u) != 0u),
    );
}

// 2D cross product
fn wedge(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// GLSL `mod` (floored), WGSL `%` is truncated.
fn glsl_mod(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}
