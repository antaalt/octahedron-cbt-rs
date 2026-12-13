//! Two tessellations, selected by [`Settings::tessellation`] (see docs/cbt-2024-port.md):
//!
//! **CBT 2020** ([`Tessellation::Leb2020`]), per frame:
//! 1. `CBT::dispatch`  : 1 thread, writes the indirect dispatch size of the split/merge pass
//!                       and the node count readback.
//! 2. `CBT::split` or `CBT::merge` (ping-pong) : one thread per leaf, updates the leaf bitfield.
//! 3. `CBT::reduce`    : sum reduction of the bitfield up to the root of the heap ([`Cbt`]).
//! 4. `Octahedron`     : task + mesh + fragment pipeline (`draw_mesh_tasks(1, 1, 1)`); the task
//!                       shader emits one 64-triangle mesh workgroup per 64 leaves.
//!
//! **CBT 2024** ([`Tessellation::Bisector2024`]), per frame:
//! 1. `Bisectors::clear`: clears the split / merge requests of the [`BisectorPool`].
//! 2. `Bisectors::merge`: `Bisectors::classify` (screen area), then a merge round (propagate,
//!    merge decide, merge apply, CBT reduction) and the CBT update (slot cache).
//! 3. [`Settings::split_rounds`] times: classify, then a split round (propagate, decide,
//!    allocate, link, CBT reduction) and the CBT update.
//! 4. `Octahedron`: same pipeline, one triangle per active slot of the pool.
//!
//! Like the C++ version this requires mesh shaders and fragment barycentrics, i.e. the
//! `EXPERIMENTAL_MESH_SHADER` and `SHADER_BARYCENTRICS` wgpu features on the Vulkan backend
//! (naga can only compile WGSL mesh shaders for Vulkan).

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::bisector::{BaseMesh, BisectorPool, SHADER_BISECTOR};
use crate::cbt::{Cbt, SHADER_CBT};
use crate::gpu::{self, bind_group, bind_group_layout, storage_binding, uniform_binding};
use crate::shader;
use crate::shader::{ShaderID, ShaderLibrary};

pub const PLANET_RADIUS: f32 = 8192.0; // in meter

/// Maximum depth of the CBT. Memory usage = 4 bytes << (depth + 1).
/// The C++ version used 28 (2 GiB heap). 24 gives a 128 MiB heap, which is exactly the
/// default wgpu `max_storage_buffer_binding_size`.
pub const CBT_MAXIMUM_DEPTH: u32 = 24;
/// Min depth must be 4 to have an octahedron shape. But more make it more spherical.
pub const CBT_MINIMUM_DEPTH: u32 = 6;
/// CBT 2024: the pool holds 2^depth bisectors (262,144), whatever their subdivision depth.
pub const BISECTOR_POOL_DEPTH: u32 = 18;
/// CBT 2024: maximum subdivision depth (same convention as the 2020 heap depth: octahedron
/// faces at 3). The 64-bit heap IDs allow 62, but it's not useful past f32 precision: at depth
/// 40, triangle legs are ~3.5 cm on the 8 km planet, about the 0.1 m near plane; past ~48 the
/// f32 UV of the vertices (and the world positions, 1 mm apart at the radius) no longer resolve.
pub const BISECTOR_MAXIMUM_DEPTH: u32 = 40;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

// ---------------------------------------------------------------------------------------------
// Shader sources
// ---------------------------------------------------------------------------------------------

// Shared by both tessellations (shaders/), CBT library constants are in cbt.rs / bisector.rs.
const SHADER_COMMON: ShaderID = shader!("common.wgsl");
const SHADER_OCTAHEDRON: ShaderID = shader!("octahedron.wgsl");
const SHADER_OCTAHEDRON_RENDER: ShaderID = shader!("octahedron_render.wgsl");
// CBT 2020 (shaders/2020/).
const SHADER_CBT_LEB: ShaderID = shader!("2020/cbt_leb.wgsl");
const SHADER_LEB: ShaderID = shader!("2020/leb.wgsl");
const SHADER_CBT_DISPATCHER: ShaderID = shader!("2020/cbt_dispatcher.wgsl");
const SHADER_CBT_SPLIT: ShaderID = shader!("2020/cbt_split.wgsl");
const SHADER_OCTAHEDRON_RENDER_LEB: ShaderID = shader!("2020/octahedron_render_leb.wgsl");
// CBT 2024 (shaders/2024/).
const SHADER_BISECTOR_CLASSIFY: ShaderID = shader!("2024/bisector_classify.wgsl");
const SHADER_OCTAHEDRON_RENDER_BISECTOR: ShaderID = shader!("2024/octahedron_render_bisector.wgsl");

// ---------------------------------------------------------------------------------------------
// Uniform buffers (layouts must match the WGSL structs)
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniformBuffer {
    pub view: Mat4,
    pub projection: Mat4,
    pub view_inverse: Mat4,
    pub projection_inverse: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OctUniformBuffer {
    debug_mode: u32,
    /// [`Tessellation::shader_value`]: TESSELLATION_LEB_2020 or TESSELLATION_BISECTOR_2024.
    tessellation: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadingUniformBuffer {
    debug_flag: u32,
    debug_mode: u32,
    _pad0: u32,
    _pad1: u32,
    sun_dir: Vec3,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CbtUniformBuffer {
    view_projection: Mat4,
    width: u32,
    height: u32,
    pixel_per_triangle: f32,
    max_depth: u32,
}

// ---------------------------------------------------------------------------------------------
// Debug settings (the ImGui panel of the C++ version)
// ---------------------------------------------------------------------------------------------

pub const OCT_DEBUG_MODES: [&str; 8] = [
    "None", "FaceID", "Barycentric", "LeafIndex", "HeapIndex", "Depth", "Checker", "Density",
];
pub const SHADING_DEBUG_MODES: [&str; 4] = ["None", "Albedo", "Normal", "Texcoord"];
pub const DEBUG_FLAG_WIREFRAME: u32 = 1 << 0;

/// Which CBT drives the tessellation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tessellation {
    /// CBT 2020: the CBT bitfield is the triangulation (square longest edge bisection).
    Leb2020,
    /// CBT 2024: bisectors in a CBT-managed pool, on the octahedron base mesh.
    Bisector2024,
}

impl Tessellation {
    /// Value of `OctUniformBuffer::tessellation` in the shaders (octahedron.wgsl constants).
    pub fn shader_value(self) -> u32 {
        match self {
            Tessellation::Leb2020 => 0,      // TESSELLATION_LEB_2020
            Tessellation::Bisector2024 => 1, // TESSELLATION_BISECTOR_2024
        }
    }
}

pub struct Settings {
    pub tessellation: Tessellation,
    pub oct_debug_mode: u32,
    pub shading_debug_mode: u32,
    pub debug_flag: u32,
    pub sun_dir_ratio: f32,
    pub sun_dir: Vec3,
    pub pixel_per_triangle: f32,
    /// CBT 2020 maximum depth (bounded by the heap, [`CBT_MAXIMUM_DEPTH`]).
    pub max_depth: u32,
    /// CBT 2024 maximum depth (bounded by [`BISECTOR_MAXIMUM_DEPTH`]).
    pub bisector_max_depth: u32,
    pub step_by_step: bool,
    pub step_requested: bool,
    pub split_enabled: bool,
    pub merge_enabled: bool,
    /// CBT 2024: split rounds per frame. A round splits one level of the requested diamonds.
    pub split_rounds: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tessellation: Tessellation::Leb2020,
            oct_debug_mode: 0,
            shading_debug_mode: 0,
            debug_flag: 0,
            sun_dir_ratio: 0.0,
            sun_dir: Vec3::Z,
            pixel_per_triangle: 50.0,
            max_depth: 22.min(CBT_MAXIMUM_DEPTH),
            bisector_max_depth: 32.min(BISECTOR_MAXIMUM_DEPTH),
            step_by_step: false,
            step_requested: false,
            split_enabled: true,
            merge_enabled: true,
            split_rounds: 4,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CbtSubdivision {
    Merge,
    Split,
}

pub fn projection_matrix(width: u32, height: u32) -> Mat4 {
    // Right handed, depth [0, 1], y-up NDC
    glam::camera::rh::proj::directx::perspective(
        60f32.to_radians(),
        width as f32 / height.max(1) as f32,
        0.1,
        PLANET_RADIUS * 4.0,
    )
}

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,

    shaders: ShaderLibrary,
    /// Compiler messages of the last failed shader reload.
    shader_error: Option<String>,
    max_mesh_workgroups: u32,
    layouts: Layouts,
    pipelines: Pipelines,

    oct_bind_group: wgpu::BindGroup,
    bisector_pool: BisectorPool,
    bisector_bind_group: wgpu::BindGroup,
    classify_bind_group: wgpu::BindGroup,
    cbt_dispatcher_bind_group: wgpu::BindGroup,
    cbt_bind_group: wgpu::BindGroup,
    cbt: Cbt,

    camera_uniform_buffer: wgpu::Buffer,
    oct_uniform_buffer: wgpu::Buffer,
    shading_uniform_buffer: wgpu::Buffer,
    cbt_uniform_buffer: wgpu::Buffer,
    cbt_dispatch_indirect_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    readback_staging_buffer: wgpu::Buffer,
    readback_pending: bool,
    readback_ready: Arc<AtomicBool>,

    node_count: u32,
    current_subdivision: CbtSubdivision,
}

/// Bind group layouts the pipelines are built against. They don't change with the shaders, so
/// the bind groups survive a shader reload.
struct Layouts {
    oct: wgpu::BindGroupLayout,
    bisector: wgpu::BindGroupLayout,
    classify: wgpu::BindGroupLayout,
    cbt: wgpu::BindGroupLayout,
    dispatcher: wgpu::BindGroupLayout,
}

/// The renderer's own pipelines, rebuilt by [`Renderer::reload_shaders`].
struct Pipelines {
    oct: wgpu::RenderPipeline,
    bisector: wgpu::RenderPipeline,
    classify: wgpu::ComputePipeline,
    cbt_dispatcher: wgpu::ComputePipeline,
    cbt_split: wgpu::ComputePipeline,
    cbt_merge: wgpu::ComputePipeline,
}

impl Renderer {
    /// `shaders`: where the module sources come from ([`ShaderLibrary::for_build`]).
    pub async fn new(window: Arc<Window>, instance: wgpu::Instance, shaders: ShaderLibrary) -> Self {
        let size = window.inner_size();
        let surface = instance
            .create_surface(window)
            .expect("failed to create surface");
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable GPU adapter");
        log::info!("Using adapter: {:?}", adapter.get_info());

        let heap_size = Cbt::heap_size_for_depth(CBT_MAXIMUM_DEPTH);
        let adapter_limits = adapter.limits();
        assert!(
            heap_size <= adapter_limits.max_storage_buffer_binding_size as u64
                && heap_size <= adapter_limits.max_buffer_size,
            "CBT heap ({heap_size} bytes) exceeds the adapter limits, lower CBT_MAXIMUM_DEPTH"
        );
        let required_features = wgpu::Features::EXPERIMENTAL_MESH_SHADER | wgpu::Features::SHADER_BARYCENTRICS;
        let missing_features = required_features - adapter.features();
        assert!(
            missing_features.is_empty(),
            "adapter {:?} ({:?}) is missing required features: {missing_features:?}",
            adapter.get_info().name,
            adapter.get_info().backend,
        );
        // Mesh shader limits default to 0, and the recommended minimum (1024 mesh workgroups)
        // only allows 64k triangles: take what the adapter offers.
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::default()
        }
        .or_better_values_from(&adapter_limits);
        let max_mesh_workgroups = adapter_limits
            .max_mesh_workgroups_per_dimension
            .min(adapter_limits.max_mesh_workgroup_total_count);
        log::info!("Max mesh workgroups: {max_mesh_workgroups} ({} triangles)", max_mesh_workgroups as u64 * 64);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Device"),
                required_features,
                required_limits,
                // SAFETY: we accept that the experimental mesh shader API may have bugs.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..Default::default()
            })
            .await
            .expect("failed to create device");

        let surface_caps = surface.get_capabilities(&adapter);
        let format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.remove_srgb_suffix() != *f)
            .unwrap_or(surface_caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            color_space: Default::default(),
        };
        surface.configure(&device, &config);
        let depth_view = create_depth_target(&device, config.width, config.height);

        // The CBT 2020 heap and the CBT 2024 bisector pool have different depths.
        let bisector_pool =
            BisectorPool::with_shaders(&device, &queue, &shaders, "bisectors", BISECTOR_POOL_DEPTH, &BaseMesh::octahedron());
        log::info!("Bisector pool: {} MiB", bisector_pool.memory_size() >> 20);

        // ------------------------------------------------------------------ Buffers
        let uniform = |label: &str, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let camera_uniform_buffer = uniform("CameraBuffer", &[0; size_of::<CameraUniformBuffer>()]);
        let oct_uniform_buffer = uniform("OctBuffer", &[0; size_of::<OctUniformBuffer>()]);
        let shading_uniform_buffer = uniform("ShadingBuffer", &[0; size_of::<ShadingUniformBuffer>()]);
        let cbt_uniform_buffer = uniform("CBTBuffer", &[0; size_of::<CbtUniformBuffer>()]);

        let cbt_dispatch_indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("CBTDispatchBuffer"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ReadbackBuffer"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ReadbackBufferStaging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // CBT 2020: the bitfield is the triangulation. Initial subdivision: the 2^minDepth
        // triangles of depth minDepth, i.e. one set bit every 2^(maxDepth - minDepth) leaves.
        let cbt = Cbt::with_shaders(&device, &shaders, "cbtHeap", CBT_MAXIMUM_DEPTH);
        let count = 1u32 << CBT_MINIMUM_DEPTH;
        let offset = cbt.capacity() / count;
        cbt.write_bits(&queue, (0..count).map(|i| i * offset));
        let cbt_heap = cbt.heap();


        // ------------------------------------------------------------------ Layouts
        use wgpu::ShaderStages as S;
        let task_mesh_fragment = S::TASK | S::MESH | S::FRAGMENT;
        let oct_layout = bind_group_layout(
            &device,
            "OctLayout",
            &[
                (task_mesh_fragment, uniform_binding(false)), // CameraUBO
                (task_mesh_fragment, uniform_binding(false)), // OctUBO
                (task_mesh_fragment, uniform_binding(false)), // ShadingUBO
                (task_mesh_fragment, storage_binding(true)),  // CbtHeap
            ],
        );
        let bisector_layout = bind_group_layout(
            &device,
            "OctBisectorLayout",
            &[
                (task_mesh_fragment, uniform_binding(false)), // CameraUBO
                (task_mesh_fragment, uniform_binding(false)), // OctUBO
                (task_mesh_fragment, uniform_binding(false)), // ShadingUBO
                (S::TASK | S::MESH, storage_binding(true)),   // CbtHeap
                (S::MESH, storage_binding(true)),             // CbtSlots
                (S::MESH, storage_binding(true)),             // Bisectors
                (S::MESH, storage_binding(true)),             // BaseMesh
            ],
        );
        let classify_layout = bind_group_layout(
            &device,
            "BisectorClassifyLayout",
            &[
                (S::COMPUTE, uniform_binding(false)), // cbtUBO
                (S::COMPUTE, storage_binding(true)),  // CbtHeap
                (S::COMPUTE, storage_binding(true)),  // CbtSlots
                (S::COMPUTE, storage_binding(true)),  // Bisectors
                (S::COMPUTE, storage_binding(true)),  // BaseMesh
                (S::COMPUTE, storage_binding(false)), // Commands
            ],
        );
        let cbt_layout = bind_group_layout(
            &device,
            "CbtLayout",
            &[
                (S::COMPUTE, storage_binding(false)), // cbtHeap
                (S::COMPUTE, uniform_binding(false)), // cbtUBO
            ],
        );
        let dispatcher_layout = bind_group_layout(
            &device,
            "CbtDispatcherLayout",
            &[
                (S::COMPUTE, storage_binding(true)),  // cbtHeap
                (S::COMPUTE, storage_binding(false)), // cbtDispatch
                (S::COMPUTE, storage_binding(false)), // readback
            ],
        );

        let layouts = Layouts {
            oct: oct_layout,
            bisector: bisector_layout,
            classify: classify_layout,
            cbt: cbt_layout,
            dispatcher: dispatcher_layout,
        };

        // ------------------------------------------------------------------ Pipelines
        let pipelines =
            Self::build_pipelines(&device, &shaders, &layouts, config.format, max_mesh_workgroups, &bisector_pool.defines())
                .unwrap_or_else(|e| panic!("{e}"));

        // ------------------------------------------------------------------ Bind groups
        let oct_bind_group = bind_group(
            &device,
            "Set",
            &layouts.oct,
            &[
                camera_uniform_buffer.as_entire_binding(),
                oct_uniform_buffer.as_entire_binding(),
                shading_uniform_buffer.as_entire_binding(),
                cbt_heap.as_entire_binding(),
            ],
        );
        let bisector_bind_group = bind_group(
            &device,
            "OctBisectorSet",
            &layouts.bisector,
            &[
                camera_uniform_buffer.as_entire_binding(),
                oct_uniform_buffer.as_entire_binding(),
                shading_uniform_buffer.as_entire_binding(),
                bisector_pool.cbt().heap().as_entire_binding(),
                bisector_pool.cbt().slots().as_entire_binding(),
                bisector_pool.bisectors().as_entire_binding(),
                bisector_pool.base_mesh().as_entire_binding(),
            ],
        );
        let classify_bind_group = bind_group(
            &device,
            "BisectorClassifySet",
            &layouts.classify,
            &[
                cbt_uniform_buffer.as_entire_binding(),
                bisector_pool.cbt().heap().as_entire_binding(),
                bisector_pool.cbt().slots().as_entire_binding(),
                bisector_pool.bisectors().as_entire_binding(),
                bisector_pool.base_mesh().as_entire_binding(),
                bisector_pool.commands().as_entire_binding(),
            ],
        );
        let cbt_bind_group = bind_group(
            &device,
            "CbtSet",
            &layouts.cbt,
            &[cbt_heap.as_entire_binding(), cbt_uniform_buffer.as_entire_binding()],
        );
        let cbt_dispatcher_bind_group = bind_group(
            &device,
            "CbtDispatcherSet",
            &layouts.dispatcher,
            &[
                cbt_heap.as_entire_binding(),
                cbt_dispatch_indirect_buffer.as_entire_binding(),
                readback_buffer.as_entire_binding(),
            ],
        );

        Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            shaders,
            shader_error: None,
            max_mesh_workgroups,
            layouts,
            pipelines,
            oct_bind_group,
            bisector_pool,
            bisector_bind_group,
            classify_bind_group,
            cbt_dispatcher_bind_group,
            cbt_bind_group,
            cbt,
            camera_uniform_buffer,
            oct_uniform_buffer,
            shading_uniform_buffer,
            cbt_uniform_buffer,
            cbt_dispatch_indirect_buffer,
            readback_buffer,
            readback_staging_buffer,
            readback_pending: false,
            readback_ready: Arc::new(AtomicBool::new(false)),
            node_count: 0,
            current_subdivision: CbtSubdivision::Split,
        }
    }

    /// The renderer's pipelines from the current sources of `shaders`.
    fn build_pipelines(
        device: &wgpu::Device,
        shaders: &ShaderLibrary,
        layouts: &Layouts,
        format: wgpu::TextureFormat,
        max_mesh_workgroups: u32,
        bisector_defines: &str,
    ) -> Result<Pipelines, String> {
        let leb_defines = format!("const CBT_DEPTH: u32 = {CBT_MAXIMUM_DEPTH}u;");
        let mesh_defines = format!("const MAX_MESH_WORKGROUPS: u32 = {max_mesh_workgroups}u;");
        let render_parts = [SHADER_COMMON, SHADER_OCTAHEDRON, SHADER_OCTAHEDRON_RENDER];
        let oct_module = create_mesh_shader(
            device,
            shaders,
            "octahedron",
            &[&render_parts[..], &[SHADER_CBT, SHADER_CBT_LEB, SHADER_LEB, SHADER_OCTAHEDRON_RENDER_LEB]].concat(),
            &format!("{mesh_defines}\n{leb_defines}"),
        )?;
        let bisector_module = create_mesh_shader(
            device,
            shaders,
            "octahedron-bisector",
            &[&render_parts[..], &[SHADER_CBT, SHADER_BISECTOR, SHADER_OCTAHEDRON_RENDER_BISECTOR]].concat(),
            &format!("{mesh_defines}\n{bisector_defines}"),
        )?;
        let classify_module = create_shader(
            device,
            shaders,
            "bisector-classify",
            &[SHADER_COMMON, SHADER_OCTAHEDRON, SHADER_CBT, SHADER_BISECTOR, SHADER_BISECTOR_CLASSIFY],
            &format!("{bisector_defines}\nconst BISECTOR_MIN_DEPTH: u32 = {CBT_MINIMUM_DEPTH}u;"),
        )?;
        let dispatcher_module = create_shader(
            device,
            shaders,
            "cbt-dispatcher",
            &[SHADER_COMMON, SHADER_CBT, SHADER_CBT_LEB, SHADER_CBT_DISPATCHER],
            &leb_defines,
        )?;
        let split_parts = [SHADER_COMMON, SHADER_CBT, SHADER_CBT_LEB, SHADER_LEB, SHADER_OCTAHEDRON, SHADER_CBT_SPLIT];
        let split_module = create_shader(
            device,
            shaders,
            "cbt-split",
            &split_parts,
            &format!("{leb_defines}\nconst CBT_SPLIT_PASS: bool = true;"),
        )?;
        let merge_module = create_shader(
            device,
            shaders,
            "cbt-merge",
            &split_parts,
            &format!("{leb_defines}\nconst CBT_SPLIT_PASS: bool = false;"),
        )?;

        let compute_pipeline = |label: &str, layout: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry: &str| {
            gpu::compute_pipeline(device, label, layout, module, entry)
        };
        Ok(Pipelines {
            oct: create_mesh_pipeline(device, "oct", &layouts.oct, &oct_module, format),
            bisector: create_mesh_pipeline(device, "oct-bisector", &layouts.bisector, &bisector_module, format),
            classify: compute_pipeline("BisectorClassify", &layouts.classify, &classify_module, "bisector_classify"),
            cbt_dispatcher: compute_pipeline("CBTDispatcher", &layouts.dispatcher, &dispatcher_module, "cbt_dispatcher"),
            cbt_split: compute_pipeline("CBTSplit", &layouts.cbt, &split_module, "cbt_split_and_merge"),
            cbt_merge: compute_pipeline("CBTMerge", &layouts.cbt, &merge_module, "cbt_split_and_merge"),
        })
    }

    /// Re-reads the shader files that changed on disk (all of them if `force`) and rebuilds
    /// every pipeline: the renderer's, the CBT 2020's and the bisector pool's. All or nothing:
    /// on a compile or validation error the previous pipelines stay, and the error is kept in
    /// [`Renderer::shader_error`]. Buffers and bind groups are kept, so the tessellation state
    /// survives. Does nothing with embedded sources.
    pub fn reload_shaders(&mut self, force: bool) {
        if !self.shaders.is_from_disk() {
            return;
        }
        let changed = self.shaders.reload_changed();
        if changed.is_empty() && !force {
            return;
        }
        let what = if changed.is_empty() { "forced".to_owned() } else { changed.join(", ") };
        let start = std::time::Instant::now();
        let result = gpu::try_build(&self.device, || {
            let pipelines = Self::build_pipelines(
                &self.device,
                &self.shaders,
                &self.layouts,
                self.config.format,
                self.max_mesh_workgroups,
                &self.bisector_pool.defines(),
            )?;
            let cbt = self.cbt.create_pipelines(&self.device, &self.shaders)?;
            let bisector_pool = self.bisector_pool.create_pipelines(&self.device, &self.shaders)?;
            Ok((pipelines, cbt, bisector_pool))
        });
        match result {
            Ok((pipelines, cbt, bisector_pool)) => {
                self.pipelines = pipelines;
                self.cbt.set_pipelines(cbt);
                self.bisector_pool.set_pipelines(bisector_pool);
                self.shader_error = None;
                log::info!("Shaders reloaded ({what}) in {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);
            }
            Err(error) => {
                log::error!("Shader reload ({what}) failed, keeping the previous pipelines:\n{error}");
                self.shader_error = Some(error);
            }
        }
    }

    /// Compiler messages of the last failed shader reload, until a reload succeeds.
    pub fn shader_error(&self) -> Option<&str> {
        self.shader_error.as_deref()
    }

    /// Whether `path` (from a file watcher) is a shader file one of the modules is made of.
    pub fn uses_shader_file(&self, path: &std::path::Path) -> bool {
        self.shaders.find(path).is_some()
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.config.format
    }
    pub fn width(&self) -> u32 {
        self.config.width
    }
    pub fn height(&self) -> u32 {
        self.config.height
    }
    /// Leaf (triangle) count read back from the GPU, a few frames late.
    pub fn node_count(&self) -> u32 {
        self.node_count
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_target(&self.device, width, height);
    }

    /// Renders a frame. `overlay` records extra passes (the UI) on top of the frame, in the
    /// same encoder, after the octahedron pass.
    pub fn render(
        &mut self,
        view: Mat4,
        settings: &mut Settings,
        overlay: impl FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    ) {
        // ---------------------------------------------------------------- Readback
        let _ = self.device.poll(wgpu::PollType::Poll);
        if self.readback_pending && self.readback_ready.load(Ordering::Acquire) {
            {
                if let Ok(data) = self.readback_staging_buffer.slice(..).get_mapped_range() {
                    self.node_count = *bytemuck::from_bytes::<u32>(&data[..4]);
                }
            }
            self.readback_staging_buffer.unmap();
            self.readback_ready.store(false, Ordering::Release);
            self.readback_pending = false;
        }

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let frame_view = frame.texture.create_view(&Default::default());

        // ---------------------------------------------------------------- Uniform updates
        let projection = projection_matrix(self.config.width, self.config.height);
        let camera = CameraUniformBuffer {
            view,
            projection,
            view_inverse: view.inverse(),
            projection_inverse: projection.inverse(),
        };
        let oct = OctUniformBuffer {
            debug_mode: settings.oct_debug_mode,
            tessellation: settings.tessellation.shader_value(),
            _pad: [0; 2],
        };
        let shading = ShadingUniformBuffer {
            debug_flag: settings.debug_flag,
            debug_mode: settings.shading_debug_mode,
            _pad0: 0,
            _pad1: 0,
            sun_dir: settings.sun_dir,
            _pad2: 0,
        };
        let cbt = CbtUniformBuffer {
            view_projection: projection * view,
            width: self.config.width,
            height: self.config.height,
            pixel_per_triangle: settings.pixel_per_triangle,
            max_depth: match settings.tessellation {
                Tessellation::Leb2020 => settings.max_depth,
                Tessellation::Bisector2024 => settings.bisector_max_depth,
            },
        };
        self.queue.write_buffer(&self.camera_uniform_buffer, 0, bytemuck::bytes_of(&camera));
        self.queue.write_buffer(&self.oct_uniform_buffer, 0, bytemuck::bytes_of(&oct));
        self.queue.write_buffer(&self.shading_uniform_buffer, 0, bytemuck::bytes_of(&shading));
        self.queue.write_buffer(&self.cbt_uniform_buffer, 0, bytemuck::bytes_of(&cbt));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Frame") });
        let start_readback = !self.readback_pending;
        match settings.tessellation {
            Tessellation::Leb2020 => self.encode_leb_2020(&mut encoder, settings, start_readback),
            Tessellation::Bisector2024 => self.encode_bisector_2024(&mut encoder, settings, start_readback),
        }

        // ---------------------------------------------------------------- Octahedron
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Octahedron"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.8, g: 0.8, b: 0.8, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            match settings.tessellation {
                Tessellation::Leb2020 => {
                    pass.set_pipeline(&self.pipelines.oct);
                    pass.set_bind_group(0, &self.oct_bind_group, &[]);
                }
                Tessellation::Bisector2024 => {
                    pass.set_pipeline(&self.pipelines.bisector);
                    pass.set_bind_group(0, &self.bisector_bind_group, &[]);
                }
            }
            pass.draw_mesh_tasks(1, 1, 1);
        }

        overlay(&self.device, &self.queue, &mut encoder, &frame_view);

        self.queue.submit(Some(encoder.finish()));

        if start_readback {
            self.readback_pending = true;
            let ready = self.readback_ready.clone();
            self.readback_staging_buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    if result.is_ok() {
                        ready.store(true, Ordering::Release);
                    }
                });
        }

        self.queue.present(frame);
    }

    /// CBT 2020: split or merge (ping-pong), then reduction. The dispatcher writes the leaf
    /// count for the readback.
    fn encode_leb_2020(&mut self, encoder: &mut wgpu::CommandEncoder, settings: &mut Settings, start_readback: bool) {
        // ---------------------------------------------------------------- Split / merge ping-pong
        if !settings.merge_enabled && self.current_subdivision == CbtSubdivision::Merge {
            self.current_subdivision = CbtSubdivision::Split;
        }
        if !settings.split_enabled && self.current_subdivision == CbtSubdivision::Split {
            self.current_subdivision = CbtSubdivision::Merge;
        }
        let debug_run = !settings.step_by_step || settings.step_requested;
        let run_split = debug_run && settings.split_enabled && self.current_subdivision == CbtSubdivision::Split;
        let run_merge = debug_run && settings.merge_enabled && self.current_subdivision == CbtSubdivision::Merge;

        // ---------------------------------------------------------------- CBT compute
        if run_split || run_merge {
            // Separate pass: the dispatch buffer is written as storage here and read as indirect below.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CBT::dispatch"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.cbt_dispatcher);
            pass.set_bind_group(0, &self.cbt_dispatcher_bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CBT"),
                timestamp_writes: None,
            });
            if run_split || run_merge {
                pass.push_debug_group(if run_split { "CBT::split" } else { "CBT::merge" });
                pass.set_pipeline(if run_split { &self.pipelines.cbt_split } else { &self.pipelines.cbt_merge });
                pass.set_bind_group(0, &self.cbt_bind_group, &[]);
                pass.dispatch_workgroups_indirect(&self.cbt_dispatch_indirect_buffer, 0);
                pass.pop_debug_group();
            }

            // ping pong between split & merge
            self.current_subdivision = match self.current_subdivision {
                CbtSubdivision::Merge => CbtSubdivision::Split,
                CbtSubdivision::Split => CbtSubdivision::Merge,
            };
            settings.step_requested = false;

            // wgpu inserts the storage barriers between dispatches of a compute pass.
            self.cbt.encode_reduction(&mut pass);
        }

        if start_readback {
            encoder.copy_buffer_to_buffer(&self.readback_buffer, 0, &self.readback_staging_buffer, 0, 16);
        }
    }

    /// CBT 2024: one merge round, then the split rounds. The leaf count readback is the
    /// allocator's active count.
    fn encode_bisector_2024(&mut self, encoder: &mut wgpu::CommandEncoder, settings: &mut Settings, start_readback: bool) {
        let pool = &self.bisector_pool;
        let debug_run = !settings.step_by_step || settings.step_requested;
        settings.step_requested = false;
        if debug_run && (settings.split_enabled || settings.merge_enabled) {
            pool.encode_clear_commands(&mut encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Bisectors::clear"),
                timestamp_writes: None,
            }));
            // Merge first: it is blocked by the split requests of the same classification.
            let merge_rounds = u32::from(settings.merge_enabled);
            let split_rounds = if settings.split_enabled { settings.split_rounds } else { 0 };
            for round in 0..merge_rounds + split_rounds {
                let merge = round < merge_rounds;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(if merge { "Bisectors::merge" } else { "Bisectors::split" }),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipelines.classify);
                    pass.set_bind_group(0, &self.classify_bind_group, &[]);
                    pass.dispatch_workgroups_indirect(pool.cbt().active_dispatch_args(), 0);
                    if merge {
                        pool.encode_merge_round(&mut pass);
                    } else {
                        pool.encode_split_round(&mut pass);
                    }
                }
                // Own pass: writes the indirect arguments of the next round.
                pool.cbt().encode_update(&mut encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Bisectors::update"),
                    timestamp_writes: None,
                }));
            }
        }
        let cbt = pool.cbt();
        if start_readback {
            // CbtAllocator::active_count
            encoder.copy_buffer_to_buffer(cbt.allocator(), 8, &self.readback_staging_buffer, 0, 4);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

/// WGSL constants shared by every renderer module (the C++ shader macros).
fn renderer_defines(extra: &str) -> String {
    format!(
        "const PLANET_RADIUS: f32 = {PLANET_RADIUS:?};
const CBT_MAXIMUM_DEPTH: u32 = {CBT_MAXIMUM_DEPTH}u;
{extra}"
    )
}

/// Task + mesh + fragment module.
fn create_mesh_shader(
    device: &wgpu::Device,
    shaders: &ShaderLibrary,
    label: &str,
    parts: &[ShaderID],
    defines: &str,
) -> Result<wgpu::ShaderModule, String> {
    let source = gpu::ComposedSource::new(shaders, parts, &renderer_defines(defines), "enable wgpu_mesh_shader;");
    // SAFETY: as recommended for mesh shaders, skip runtime checks to avoid the costly
    // zero initialization of the mesh output workgroup memory. Heap indices and slots are in
    // range by construction of the CBT and all loops terminate.
    gpu::try_create_module(device, label, &source, |text| unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(Cow::Owned(text)) },
            wgpu::ShaderRuntimeChecks::unchecked(),
        )
    })
}

fn create_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        task: Some(wgpu::TaskState { module, entry_point: Some("ts_main"), compilation_options: Default::default() }),
        mesh: wgpu::MeshState { module, entry_point: Some("ms_main"), compilation_options: Default::default() },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_shader(
    device: &wgpu::Device,
    shaders: &ShaderLibrary,
    label: &str,
    parts: &[ShaderID],
    defines: &str,
) -> Result<wgpu::ShaderModule, String> {
    gpu::try_create_shader(device, shaders, label, parts, &renderer_defines(defines))
}

fn create_depth_target(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("DepthTarget"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
