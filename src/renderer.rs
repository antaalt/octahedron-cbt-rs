//! Per frame:
//! 1. `CBT::dispatch`  : 1 thread, writes the indirect dispatch size of the split/merge pass
//!                       and the node count readback.
//! 2. `CBT::split` or `CBT::merge` (ping-pong) : one thread per leaf, updates the leaf bitfield.
//! 3. `CBT::reduce`    : sum reduction of the bitfield up to the root of the heap.
//! 4. `Octahedron`     : task + mesh + fragment pipeline (`draw_mesh_tasks(1, 1, 1)`); the task
//!                       shader emits one 64-triangle mesh workgroup per 64 leaves.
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

pub const PLANET_RADIUS: f32 = 8192.0; // in meter

/// Maximum depth of the CBT. Memory usage = 4 bytes << (depth + 1).
/// The C++ version used 28 (2 GiB heap). 24 gives a 128 MiB heap, which is exactly the
/// default wgpu `max_storage_buffer_binding_size`.
pub const CBT_MAXIMUM_DEPTH: u32 = 24;
/// Min depth must be 4 to have an octahedron shape. But more make it more spherical.
pub const CBT_MINIMUM_DEPTH: u32 = 6;

const fn cbt_max_leaf_node_count() -> u32 {
    1 << CBT_MAXIMUM_DEPTH
}
/// Number of nodes of the binary tree.
const fn cbt_heap_count() -> u32 {
    (1 << (CBT_MAXIMUM_DEPTH + 1)) - 1
}

// Must match cbt_reduction.wgsl
const REDUCTION_GROUP_BIT: u32 = 8;
const REDUCTION_GROUP_SIZE: u32 = 1 << REDUCTION_GROUP_BIT;
const REDUCE_PASS_COUNT: u32 = CBT_MAXIMUM_DEPTH.div_ceil(REDUCTION_GROUP_BIT);

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

// ---------------------------------------------------------------------------------------------
// Shader sources
// ---------------------------------------------------------------------------------------------

const SHADER_COMMON: &str = include_str!("../shaders/common.wgsl");
const SHADER_CBT: &str = include_str!("../shaders/cbt.wgsl");
const SHADER_LEB: &str = include_str!("../shaders/leb.wgsl");
const SHADER_OCTAHEDRON: &str = include_str!("../shaders/octahedron.wgsl");
const SHADER_CBT_DISPATCHER: &str = include_str!("../shaders/cbt_dispatcher.wgsl");
const SHADER_CBT_REDUCTION: &str = include_str!("../shaders/cbt_reduction.wgsl");
const SHADER_CBT_SPLIT: &str = include_str!("../shaders/cbt_split.wgsl");
const SHADER_OCTAHEDRON_RENDER: &str = include_str!("../shaders/octahedron_render.wgsl");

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
    _pad: [u32; 3],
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

pub struct Settings {
    pub oct_debug_mode: u32,
    pub shading_debug_mode: u32,
    pub debug_flag: u32,
    pub sun_dir_ratio: f32,
    pub sun_dir: Vec3,
    pub pixel_per_triangle: f32,
    pub max_depth: u32,
    pub step_by_step: bool,
    pub step_requested: bool,
    pub split_enabled: bool,
    pub merge_enabled: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            oct_debug_mode: 0,
            shading_debug_mode: 0,
            debug_flag: 0,
            sun_dir_ratio: 0.0,
            sun_dir: Vec3::Z,
            pixel_per_triangle: 50.0,
            max_depth: 22.min(CBT_MAXIMUM_DEPTH),
            step_by_step: false,
            step_requested: false,
            split_enabled: true,
            merge_enabled: true,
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

    oct_pipeline: wgpu::RenderPipeline,
    oct_bind_group: wgpu::BindGroup,
    cbt_dispatcher_pipeline: wgpu::ComputePipeline,
    cbt_dispatcher_bind_group: wgpu::BindGroup,
    cbt_split_pipeline: wgpu::ComputePipeline,
    cbt_merge_pipeline: wgpu::ComputePipeline,
    cbt_bind_group: wgpu::BindGroup,
    cbt_reduction_pipeline: wgpu::ComputePipeline,
    cbt_reduction_bind_group: wgpu::BindGroup,
    cbt_reduction_stride: u32,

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

impl Renderer {
    pub async fn new(window: Arc<Window>, instance: wgpu::Instance) -> Self {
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

        let heap_size = (cbt_heap_count() as u64 + 1) * size_of::<u32>() as u64;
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

        // ------------------------------------------------------------------ Shaders
        let oct_source = shader_source(
            &[SHADER_COMMON, SHADER_CBT, SHADER_LEB, SHADER_OCTAHEDRON, SHADER_OCTAHEDRON_RENDER],
            &format!("const MAX_MESH_WORKGROUPS: u32 = {max_mesh_workgroups}u;"),
            "enable wgpu_mesh_shader;",
        );
        // SAFETY: as recommended for mesh shaders, skip runtime checks to avoid the costly
        // zero initialization of the mesh output workgroup memory. Heap indices are in range by
        // construction of the CBT and all loops terminate.
        let oct_module = create_checked_shader(&device, "octahedron", || unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some("octahedron"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Owned(oct_source)),
                },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        });
        let dispatcher_module = create_shader(
            &device,
            "cbt-dispatcher",
            &[SHADER_COMMON, SHADER_CBT, SHADER_CBT_DISPATCHER],
            "",
        );
        let reduction_module = create_shader(
            &device,
            "cbt-reduction",
            &[SHADER_COMMON, SHADER_CBT, SHADER_CBT_REDUCTION],
            "",
        );
        let split_parts = [SHADER_COMMON, SHADER_CBT, SHADER_LEB, SHADER_OCTAHEDRON, SHADER_CBT_SPLIT];
        let split_module = create_shader(
            &device,
            "cbt-split",
            &split_parts,
            "const CBT_SPLIT_PASS: bool = true;",
        );
        let merge_module = create_shader(
            &device,
            "cbt-merge",
            &split_parts,
            "const CBT_SPLIT_PASS: bool = false;",
        );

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

        // +1 cuz tree heap index start at 1. Buffers are zero initialized by wgpu, so only
        // the leaf bits of the initial subdivision (2^minDepth triangles) are uploaded.
        let cbt_heap = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cbtHeap"),
            size: heap_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count = 1u32 << CBT_MINIMUM_DEPTH;
        let offset = cbt_max_leaf_node_count() / count;
        for i in 0..count {
            let index = (1u64 << CBT_MAXIMUM_DEPTH) + (i * offset) as u64;
            queue.write_buffer(&cbt_heap, index * 4, bytemuck::bytes_of(&1u32));
        }

        // One uniform slot per reduction pass, selected with a dynamic offset
        // (replaces the push constant of the C++ version).
        let cbt_reduction_stride = device.limits().min_uniform_buffer_offset_alignment;
        let mut reduction_params = vec![0u8; (cbt_reduction_stride * REDUCE_PASS_COUNT) as usize];
        for i_pass in 0..REDUCE_PASS_COUNT {
            let depth_to_reduce = CBT_MAXIMUM_DEPTH - i_pass * REDUCTION_GROUP_BIT;
            let start = (i_pass * cbt_reduction_stride) as usize;
            reduction_params[start..start + 4].copy_from_slice(&depth_to_reduce.to_ne_bytes());
        }
        let cbt_reduction_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("CBTReductionParams"),
            contents: &reduction_params,
            usage: wgpu::BufferUsages::UNIFORM,
        });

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
        let cbt_layout = bind_group_layout(
            &device,
            "CbtLayout",
            &[
                (S::COMPUTE, storage_binding(false)), // cbtHeap
                (S::COMPUTE, uniform_binding(false)), // cbtUBO
            ],
        );
        let reduction_layout = bind_group_layout(
            &device,
            "CbtReductionLayout",
            &[
                (S::COMPUTE, storage_binding(false)), // cbtHeap
                (S::COMPUTE, uniform_binding(true)),  // depth to reduce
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

        // ------------------------------------------------------------------ Pipelines
        let oct_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oct"),
            bind_group_layouts: &[Some(&oct_layout)],
            immediate_size: 0,
        });
        let oct_pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: Some("oct"),
            layout: Some(&oct_pipeline_layout),
            task: Some(wgpu::TaskState {
                module: &oct_module,
                entry_point: Some("ts_main"),
                compilation_options: Default::default(),
            }),
            mesh: wgpu::MeshState {
                module: &oct_module,
                entry_point: Some("ms_main"),
                compilation_options: Default::default(),
            },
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
                module: &oct_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(config.format.into())],
            }),
            multiview: None,
            cache: None,
        });

        let compute_pipeline = |label: &str, layout: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cbt_dispatcher_pipeline = compute_pipeline("CBTDispatcher", &dispatcher_layout, &dispatcher_module, "cbt_dispatcher");
        let cbt_split_pipeline = compute_pipeline("CBTSplit", &cbt_layout, &split_module, "cbt_split_and_merge");
        let cbt_merge_pipeline = compute_pipeline("CBTMerge", &cbt_layout, &merge_module, "cbt_split_and_merge");
        let cbt_reduction_pipeline = compute_pipeline("CBT", &reduction_layout, &reduction_module, "cbt_heap_reduction");

        // ------------------------------------------------------------------ Bind groups
        let oct_bind_group = bind_group(
            &device,
            "Set",
            &oct_layout,
            &[
                camera_uniform_buffer.as_entire_binding(),
                oct_uniform_buffer.as_entire_binding(),
                shading_uniform_buffer.as_entire_binding(),
                cbt_heap.as_entire_binding(),
            ],
        );
        let cbt_bind_group = bind_group(
            &device,
            "CbtSet",
            &cbt_layout,
            &[cbt_heap.as_entire_binding(), cbt_uniform_buffer.as_entire_binding()],
        );
        let cbt_reduction_bind_group = bind_group(
            &device,
            "CbtReductionSet",
            &reduction_layout,
            &[
                cbt_heap.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &cbt_reduction_params_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            ],
        );
        let cbt_dispatcher_bind_group = bind_group(
            &device,
            "CbtDispatcherSet",
            &dispatcher_layout,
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
            oct_pipeline,
            oct_bind_group,
            cbt_dispatcher_pipeline,
            cbt_dispatcher_bind_group,
            cbt_split_pipeline,
            cbt_merge_pipeline,
            cbt_bind_group,
            cbt_reduction_pipeline,
            cbt_reduction_bind_group,
            cbt_reduction_stride,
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
        let oct = OctUniformBuffer { debug_mode: settings.oct_debug_mode, _pad: [0; 3] };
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
            max_depth: settings.max_depth,
        };
        self.queue.write_buffer(&self.camera_uniform_buffer, 0, bytemuck::bytes_of(&camera));
        self.queue.write_buffer(&self.oct_uniform_buffer, 0, bytemuck::bytes_of(&oct));
        self.queue.write_buffer(&self.shading_uniform_buffer, 0, bytemuck::bytes_of(&shading));
        self.queue.write_buffer(&self.cbt_uniform_buffer, 0, bytemuck::bytes_of(&cbt));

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

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Frame") });

        // ---------------------------------------------------------------- CBT compute
        if run_split || run_merge {
            // Separate pass: the dispatch buffer is written as storage here and read as indirect below.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CBT::dispatch"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cbt_dispatcher_pipeline);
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
                pass.set_pipeline(if run_split { &self.cbt_split_pipeline } else { &self.cbt_merge_pipeline });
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
            pass.push_debug_group("CBT::reduce");
            pass.set_pipeline(&self.cbt_reduction_pipeline);
            for i_pass in 0..REDUCE_PASS_COUNT {
                let depth_to_reduce = CBT_MAXIMUM_DEPTH - i_pass * REDUCTION_GROUP_BIT;
                pass.set_bind_group(0, &self.cbt_reduction_bind_group, &[i_pass * self.cbt_reduction_stride]);
                pass.dispatch_workgroups((1u32 << (depth_to_reduce - 1)).div_ceil(REDUCTION_GROUP_SIZE), 1, 1);
            }
            pass.pop_debug_group();
        }

        let start_readback = !self.readback_pending;
        if start_readback {
            encoder.copy_buffer_to_buffer(&self.readback_buffer, 0, &self.readback_staging_buffer, 0, 16);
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
            pass.set_pipeline(&self.oct_pipeline);
            pass.set_bind_group(0, &self.oct_bind_group, &[]);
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
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

/// Concatenates the WGSL parts. `directives` (`enable ...;`) must come first in a module.
fn shader_source(parts: &[&str], defines: &str, directives: &str) -> String {
    // Equivalent of the C++ macros PLANET_RADIUS / CBT_MAXIMUM_DEPTH (+ per-shader defines).
    let mut source = format!(
        "{directives}\nconst PLANET_RADIUS: f32 = {PLANET_RADIUS:?};\nconst CBT_MAXIMUM_DEPTH: u32 = {CBT_MAXIMUM_DEPTH}u;\n{defines}\n"
    );
    for part in parts {
        source.push_str(part);
        source.push('\n');
    }
    source
}

fn create_shader(device: &wgpu::Device, label: &str, parts: &[&str], defines: &str) -> wgpu::ShaderModule {
    create_checked_shader(device, label, || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source(parts, defines, ""))),
        })
    })
}

/// Creates a shader module and panics with the full compiler messages (line numbers refer to
/// the concatenated source) instead of wgpu's generic "parsing error".
fn create_checked_shader(
    device: &wgpu::Device,
    label: &str,
    create: impl FnOnce() -> wgpu::ShaderModule,
) -> wgpu::ShaderModule {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = create();
    let error = pollster::block_on(scope.pop());
    let info = pollster::block_on(module.get_compilation_info());
    for message in &info.messages {
        let line = message.location.map(|l| l.line_number).unwrap_or(0);
        log::error!("shader '{label}' line {line}: {}", message.message);
    }
    if let Some(error) = error {
        panic!("failed to compile shader '{label}': {error}");
    }
    module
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

fn uniform_binding(has_dynamic_offset: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset,
        min_binding_size: None,
    }
}

fn storage_binding(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn bind_group_layout(
    device: &wgpu::Device,
    label: &str,
    bindings: &[(wgpu::ShaderStages, wgpu::BindingType)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .enumerate()
        .map(|(i, (visibility, ty))| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: *visibility,
            ty: *ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource],
) -> wgpu::BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(i, resource)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}
