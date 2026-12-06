// Requires: common.wgsl, cbt.wgsl, cbt_leb.wgsl, leb.wgsl, octahedron.wgsl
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
@group(0) @binding(3) var<storage, read> u_heap: array<u32>;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }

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

// ---------- Task (octahedron.task) ----------
// Each leaf = 3 vert / tri, max 256 vert per mesh shader so we dispatch along workgroup.
const TRIANGLE_PER_MESHLET: u32 = 64u;

struct TaskPayload {
    unused: u32,
};
var<task_payload> s_payload: TaskPayload;

@task @payload(s_payload) @workgroup_size(1)
fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
    let leaf_node_count = heap_read(1u);
    s_payload.unused = 0u;
    let patch_count = (leaf_node_count + TRIANGLE_PER_MESHLET - 1u) / TRIANGLE_PER_MESHLET;
    // MAX_MESH_WORKGROUPS is injected from the device limits.
    return vec3<u32>(min(patch_count, MAX_MESH_WORKGROUPS), 1u, 1u);
}

// ---------- Mesh (octahedron.mesh, entry point mainCBT) ----------
struct OctVertex {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_space_position: vec3<f32>,
    @location(1) world_space_normal: vec3<f32>,
    @location(2) oct_uv: vec2<f32>,
    @location(3) @interpolate(flat) leaf_id: u32,
    @location(4) @interpolate(flat) heap_id: u32,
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

@mesh(mesh_output) @payload(s_payload) @workgroup_size(64)
fn ms_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    // Leaf to render.
    let total_leaf_node_count = heap_read(1u);
    let group_leaf_offset = group_id.x * TRIANGLE_PER_MESHLET;

    // Same output along all workgroup.
    // (The C++ used the per-invocation offset here, the workgroup one is what was intended.)
    if (local_id.x == 0u) {
        let triangle_count = min(TRIANGLE_PER_MESHLET, total_leaf_node_count - group_leaf_offset);
        mesh_output.vertex_count = triangle_count * 3u;
        mesh_output.primitive_count = triangle_count;
    }

    let leaf_index = group_leaf_offset + local_id.x;
    if (leaf_index < total_leaf_node_count) {
        let heap_index = decode_cbt_heap_index(leaf_index);
        // Transform base triangle
        let t = decode_leb_triangle(heap_index);

        let tri_id = local_id.x;
        for (var i_vert = 0u; i_vert < 3u; i_vert++) {
            let cbt_uv = vec2<f32>(t[0][i_vert], t[1][i_vert]);

            var world_pos = spherify(compute_octahedron_pos_from_cbt_uv(cbt_uv));
            let surface_world_normal = normalize(world_pos);
            let disp = get_oct_terrain_height_high(cbt_uv) / PLANET_RADIUS; // rescaled later.
            world_pos += surface_world_normal * disp;

            let world_pos4 = S_MODEL * vec4<f32>(world_pos, 1.0);
            let vertex_id = tri_id * 3u + i_vert;
            mesh_output.vertices[vertex_id].clip_position = u_camera.projection * u_camera.view * world_pos4;
            mesh_output.vertices[vertex_id].world_space_position = world_pos4.xyz;
            mesh_output.vertices[vertex_id].world_space_normal = surface_world_normal;
            mesh_output.vertices[vertex_id].oct_uv = cbt_uv;
            mesh_output.vertices[vertex_id].leaf_id = leaf_index;
            mesh_output.vertices[vertex_id].heap_id = heap_index;
        }
        mesh_output.primitives[tri_id].indices = vec3<u32>(0u, 1u, 2u) + tri_id * 3u;
    }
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
    let disp = get_oct_terrain_height_low(cbt_uv);
    var world_pos = spherify(compute_octahedron_pos_from_cbt_uv(cbt_uv)) * PLANET_RADIUS;
    world_pos += normalize(world_pos) * disp;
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
        let height = terrain_dist - get_oct_terrain_height_low(uv);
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

@fragment
fn fs_main(a_vertex: OctVertex, @builtin(barycentric) barycentric: vec3<f32>) -> @location(0) vec4<f32> {
    // Derivatives first, while control flow is trivially uniform.
    let bary_fwidth = fwidth(barycentric);

    // Normal mapping
    let phi = atan2(a_vertex.world_space_normal.y, a_vertex.world_space_normal.x);
    let surface_world_tangent = normalize(vec3<f32>(-sin(phi), cos(phi), 0.0));
    let surface_world_binormal = normalize(cross(a_vertex.world_space_normal, surface_world_tangent));
    let eps = vec2<f32>(1.0 / (M_PI * PLANET_RADIUS), 0.0); // uv range = planet radius.
    let height_l = get_oct_terrain_height_medium(a_vertex.oct_uv - eps.xy);
    let height_r = get_oct_terrain_height_medium(a_vertex.oct_uv + eps.xy);
    let height_b = get_oct_terrain_height_medium(a_vertex.oct_uv - eps.yx);
    let height_t = get_oct_terrain_height_medium(a_vertex.oct_uv + eps.yx);
    let tangent_space_normal = normalize(vec3<f32>(height_r - height_l, height_b - height_t, 2.0));
    let tbn = mat3x3<f32>(surface_world_tangent, surface_world_binormal, a_vertex.world_space_normal);
    let world_space_normal = tbn * tangent_space_normal;

    // Shade color
    let cos_theta = saturate(dot(world_space_normal, a_vertex.world_space_normal));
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
        albedo = get_color3(firstLeadingBit(a_vertex.heap_id));
    } else if (mode == OCT_DEBUG_CHECKER) {
        albedo = checker(a_vertex.oct_uv * 10.0, vec3<f32>(0.1, 0.1, 0.1), vec3<f32>(0.8, 0.8, 0.8));
    } else if (mode == OCT_DEBUG_DENSITY) {
        let area = compute_cbt_triangle_area_on_screen(a_vertex.heap_id, u_camera.projection * u_camera.view * S_MODEL);
        albedo = vec3<f32>(area * 1000.0, 0.0, 0.0);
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
