// Shared by CBT 2020 and CBT 2024.
// Requires: common.wgsl, octahedron.wgsl, then a front end:
// 2020/octahedron_render_leb.wgsl or 2024/octahedron_render_bisector.wgsl
// Requires the EXPERIMENTAL_MESH_SHADER and SHADER_BARYCENTRICS features
// (`enable wgpu_mesh_shader;` is prepended by the Rust side, directives must come first).

// ---------- shading.glsl ----------
const DEBUG_FLAG_WIREFRAME: u32 = 1u;

const DEBUG_MODE_ALBEDO: u32 = 1u;
const DEBUG_MODE_NORMAL: u32 = 2u;
const DEBUG_MODE_TEXCOORD: u32 = 3u;

struct ShadingUniformBuffer {
    debug_flag: u32,
    debug_mode: u32,
    _pad0: u32,
    _pad1: u32,
    sun_dir: vec3<f32>,
    _pad2: u32,
};

// ---------- Bindings ----------
@group(0) @binding(0) var<uniform> u_camera: CameraUniformBuffer;
@group(0) @binding(1) var<uniform> u_oct: OctUniformBuffer;
@group(0) @binding(2) var<uniform> u_shading: ShadingUniformBuffer;
// Bindings 3+ are declared by the front end.

fn get_sun_dir() -> vec3<f32> {
    return normalize(u_shading.sun_dir);
}

fn shade(albedo: vec3<f32>, normal: vec3<f32>, texcoord: vec2<f32>, shadow: f32, bary: vec3<f32>, bary_fwidth: vec3<f32>) -> vec4<f32> {
    let sun_dir = get_sun_dir();
    let cos_theta = dot(normal, sun_dir) * 0.5 + 0.5;
    let ambient_intensity = 0.2;
    let shaded = cos_theta * albedo * shadow + albedo * ambient_intensity;

    var color = vec4<f32>(shaded, 1.0);
    // ---------- Debug modes ----------
    if (u_shading.debug_mode == DEBUG_MODE_ALBEDO) {
        color = vec4<f32>(albedo, 1.0);
    } else if (u_shading.debug_mode == DEBUG_MODE_NORMAL) {
        color = vec4<f32>(normal * 0.5 + 0.5, 1.0);
    } else if (u_shading.debug_mode == DEBUG_MODE_TEXCOORD) {
        color = vec4<f32>(texcoord, 0.0, 1.0);
    }
    // ---------- Debug flags ----------
    if ((u_shading.debug_flag & DEBUG_FLAG_WIREFRAME) != 0u) {
        // https://tchayen.github.io/posts/wireframes-with-barycentric-coordinates
        let line_width = 0.5;
        let f = step(bary_fwidth * line_width, bary);
        let wireframe = min(min(f.x, f.y), f.z);
        color = vec4<f32>(min(vec3<f32>(wireframe), color.xyz), 1.0);
    }
    return color;
}

// ---------- Meshlet output, shared by the task / mesh front ends ----------
// octahedron_render_leb.wgsl (CBT 2020) and octahedron_render_bisector.wgsl (CBT 2024) each
// define `ts_main` and `ms_main`, and emit their triangles with `emit_triangle`.
// Each leaf = 3 vert / tri, max 256 vert per mesh shader so we dispatch along workgroup.
const TRIANGLE_PER_MESHLET: u32 = 64u;

struct TaskPayload {
    unused: u32,
};
var<task_payload> s_payload: TaskPayload;

struct OctVertex {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_space_position: vec3<f32>,
    @location(1) world_space_normal: vec3<f32>,
    @location(2) oct_uv: vec2<f32>,
    @location(3) @interpolate(flat) leaf_id: u32,
    @location(4) @interpolate(flat) heap_id: u32,
    @location(5) @interpolate(flat) depth: u32,
    // Only computed in the OCT_DEBUG_DENSITY mode.
    @location(6) @interpolate(flat) screen_area: f32,
};

struct OctPrimitive {
    @builtin(triangle_indices) indices: vec3<u32>,
};

struct OctMeshOutput {
    @builtin(vertices) vertices: array<OctVertex, 192>, // TRIANGLE_PER_MESHLET * 3
    @builtin(primitives) primitives: array<OctPrimitive, 64>, // TRIANGLE_PER_MESHLET
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
};
var<workgroup> mesh_output: OctMeshOutput;

// Number of mesh workgroups for `leaf_count` triangles.
fn meshlet_count(leaf_count: u32) -> u32 {
    let patch_count = (leaf_count + TRIANGLE_PER_MESHLET - 1u) / TRIANGLE_PER_MESHLET;
    // MAX_MESH_WORKGROUPS is injected from the device limits.
    return min(patch_count, MAX_MESH_WORKGROUPS);
}

// Sets the output size of the meshlet `group_index` (call from one invocation).
fn set_meshlet_size(group_index: u32, leaf_count: u32) {
    let triangle_count = min(TRIANGLE_PER_MESHLET, leaf_count - group_index * TRIANGLE_PER_MESHLET);
    mesh_output.vertex_count = triangle_count * 3u;
    mesh_output.primitive_count = triangle_count;
}

// Emits triangle `tri_id` of the meshlet from its vertices in octahedral map UV space.
fn emit_triangle(tri_id: u32, uv: array<vec2<f32>, 3>, leaf_index: u32, heap_id: u32, depth: u32) {
    let mvp = u_camera.projection * u_camera.view;
    var screen_area = 0.0;
    if (u_oct.debug_mode == OCT_DEBUG_DENSITY) {
        screen_area = triangle_area_on_screen(uv[0], uv[1], uv[2], mvp * S_MODEL);
    }
    for (var i_vert = 0u; i_vert < 3u; i_vert++) {
        let cbt_uv = uv[i_vert];

        var world_pos = spherify(compute_octahedron_pos_from_cbt_uv(cbt_uv));
        let surface_world_normal = normalize(world_pos);
        let disp = get_terrain_height_high(world_pos) / PLANET_RADIUS; // rescaled later.
        world_pos += surface_world_normal * disp;

        let world_pos4 = S_MODEL * vec4<f32>(world_pos, 1.0);
        let vertex_id = tri_id * 3u + i_vert;
        mesh_output.vertices[vertex_id].clip_position = mvp * world_pos4;
        mesh_output.vertices[vertex_id].world_space_position = world_pos4.xyz;
        mesh_output.vertices[vertex_id].world_space_normal = surface_world_normal;
        mesh_output.vertices[vertex_id].oct_uv = cbt_uv;
        mesh_output.vertices[vertex_id].leaf_id = leaf_index;
        mesh_output.vertices[vertex_id].heap_id = heap_id;
        mesh_output.vertices[vertex_id].depth = depth;
        mesh_output.vertices[vertex_id].screen_area = screen_area;
    }
    mesh_output.primitives[tri_id].indices = vec3<u32>(0u, 1u, 2u) + tri_id * 3u;
}

// ---------- Fragment ----------
fn checker(uv: vec2<f32>, color0: vec3<f32>, color1: vec3<f32>) -> vec3<f32> {
    let check_size = 2.0;
    let fmod_result = glsl_mod(floor(check_size * uv.x) + floor(check_size * uv.y), 2.0);
    let fin = max(sign(fmod_result), 0.0);
    return mix(color0, color1, fin);
}

// Need to optimize this. Too heavy
fn calc_shadow(cbt_uv: vec2<f32>) -> f32 {
    // Frag relative world pos.
    var world_pos_normalized = spherify(compute_octahedron_pos_from_cbt_uv(cbt_uv));
    let disp = get_terrain_height_low(world_pos_normalized);
    var world_pos = world_pos_normalized * PLANET_RADIUS;
    world_pos += world_pos_normalized * disp;
    let world_dir = get_sun_dir();
    let planet_center = vec3<f32>(0.0, 0.0, 0.0);
    let min_step_size = 10.0; // meters
    // raymarch shadows
    var t = 1.0;
    var res = 1.0; // For soft shadows
    for (var i = 0u; i < 50u; i++) {
        let p = world_pos + world_dir * t;
        let uv = compute_cbt_pos_from_octahedron_pos(unspherify(p)) * 0.5 + 0.5;
        let terrain_dist = distance(p, planet_center) - PLANET_RADIUS; // only keep displacement
        let height = terrain_dist - get_terrain_height_low(world_pos_normalized);
        t += max(min_step_size, height);
        res = min(res, 16.0 * height / t);
        if (t > PLANET_RADIUS * 2.0) {
            break;
        }
        if (height < 0.0) {
            return saturate(res);
        }
    }
    return saturate(res);
}

fn compute_face_id(position: vec3<f32>) -> u32 {
    let npos = normalize(position);
    return u32(round(sign(npos.x) * 0.5 + 0.5) * 4.0 + round(sign(npos.y) * 0.5 + 0.5) * 2.0 + round(sign(npos.z) * 0.5 + 0.5));
}
// Orthonormal basis around a unit vector n, with no singularity (Duff et al. 2017).
// Columns are tangent, bitangent, normal.
fn orthonormal_basis(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}
@fragment
fn fs_main(a_vertex: OctVertex, @builtin(barycentric) barycentric: vec3<f32>) -> @location(0) vec4<f32> {
    // Derivatives first, while control flow is trivially uniform.
    let bary_fwidth = fwidth(barycentric);

    // Normal mapping
    let phi = atan2(a_vertex.world_space_normal.y, a_vertex.world_space_normal.x);
    let n = normalize(a_vertex.world_space_normal);
    //let tbn = orthonormal_basis(n);
    let surface_world_tangent = normalize(vec3<f32>(-sin(phi), cos(phi), 0.0));
    let surface_world_binormal = normalize(cross(a_vertex.world_space_normal, surface_world_tangent));
    let tbn = mat3x3<f32>(surface_world_tangent, surface_world_binormal, normalize(a_vertex.world_space_normal));
    
    // Step along the surface, in meters, as an angle on the unit sphere.
    let step = 1.0;//max(1.0, length(fwidth(a_vertex.world_space_position)));
    let eps = step / PLANET_RADIUS;
    let height_l = get_terrain_height_medium(normalize(n - tbn[0] * eps));
    let height_r = get_terrain_height_medium(normalize(n + tbn[0] * eps));
    let height_b = get_terrain_height_medium(normalize(n - tbn[1] * eps));
    let height_t = get_terrain_height_medium(normalize(n + tbn[1] * eps));
    let tangent_space_normal = normalize(vec3<f32>(height_l - height_r, height_b - height_t, 2.0));
    let world_space_normal = tbn * tangent_space_normal;

    // Shade color
    let cos_theta = saturate(dot(world_space_normal, n));
    let height = (height_l + height_r + height_b + height_t) / (4.0 * PLANET_DISPLACEMENT_RANGE);
    let snow_ratio = smoothstep(0.4, 0.6, height) * pow(cos_theta + 0.05, 5.0);
    // Rock
    let rock_albedo = mix(vec3<f32>(0.6, 0.5, 0.4) * 1.5, vec3<f32>(0.85, 0.55, 0.35) * 0.7, pow(cos_theta, 2.0));
    // Snow
    let snow_albedo = vec3<f32>(1.0, 1.0, 1.0) * 0.8;
    var albedo = mix(rock_albedo, snow_albedo, snow_ratio);

    // Shade debug
    let mode = u_oct.debug_mode;
    if (mode == OCT_DEBUG_FACE_ID) {
        albedo = get_color3(compute_face_id(a_vertex.world_space_position));
    } else if (mode == OCT_DEBUG_BARYCENTRIC) {
        albedo = barycentric;
    } else if (mode == OCT_DEBUG_LEAF_INDEX) {
        albedo = get_color3(a_vertex.leaf_id);
    } else if (mode == OCT_DEBUG_HEAP_INDEX) {
        albedo = get_color3(a_vertex.heap_id);
    } else if (mode == OCT_DEBUG_DEPTH) {
        albedo = get_color3(a_vertex.depth);
    } else if (mode == OCT_DEBUG_CHECKER) {
        albedo = checker(a_vertex.oct_uv * 10.0, vec3<f32>(0.1, 0.1, 0.1), vec3<f32>(0.8, 0.8, 0.8));
    } else if (mode == OCT_DEBUG_DENSITY) {
        albedo = vec3<f32>(a_vertex.screen_area * 1000.0, 0.0, 0.0);
    }

    return shade(
        albedo,
        normalize(world_space_normal),
        a_vertex.oct_uv,
        calc_shadow(a_vertex.oct_uv),
        barycentric,
        bary_fwidth,
    );
}
