//! Bisector pool (CBT 2024): the triangles of a longest edge bisection of a base mesh, one per
//! slot of a [`Cbt`] memory pool. See shaders/2024/bisector.wgsl for the heap ID, triangle and
//! neighbor conventions, and docs/cbt-2024-port.md.

use bytemuck::{Pod, Zeroable};

use crate::cbt::{Cbt, CbtPipelines, SHADER_CBT, SHADER_CBT_ALLOCATOR};
use crate::gpu;
use crate::shader;
use crate::shader::{ShaderID, ShaderLibrary};

pub const SHADER_BISECTOR: ShaderID = shader!("2024/bisector.wgsl");
const SHADER_BISECTOR_SPLIT: ShaderID = shader!("2024/bisector_split.wgsl");
const SHADER_BISECTOR_MERGE: ShaderID = shader!("2024/bisector_merge.wgsl");

/// Command bits of [`BisectorPool::commands`] (bisector.wgsl).
pub const BISECTOR_REQUEST_SPLIT: u32 = 1;
pub const BISECTOR_REQUEST_MERGE: u32 = 4;

/// No neighbor (mesh boundary).
pub const BISECTOR_NONE: u32 = u32::MAX;

/// `Bisector` in bisector.wgsl (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Bisector {
    /// u64 heap ID as (low, high).
    pub heap_id: [u32; 2],
    pub next: u32,
    pub prev: u32,
    pub twin: u32,
    pub flags: u32,
}

impl Bisector {
    pub fn heap_id(&self) -> u64 {
        self.heap_id[0] as u64 | (self.heap_id[1] as u64) << 32
    }
}

/// `UvTriangle` in bisector.wgsl: (v0, v1, v2), longest edge v2 -> v0.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct UvTriangle {
    pub v: [[f32; 2]; 3],
}

/// Neighbors of a base triangle, as base triangle indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Neighbors {
    /// Across (v1, v2).
    pub next: u32,
    /// Across (v0, v1).
    pub prev: u32,
    /// Across (v2, v0), the longest edge.
    pub twin: u32,
}

/// Base mesh of the bisection. Each triangle must be bisectable along v2 -> v0, and its twin
/// must share that edge, so that the root bisectors form a conforming triangulation.
pub struct BaseMesh {
    pub triangles: Vec<UvTriangle>,
    pub neighbors: Vec<Neighbors>,
}

impl BaseMesh {
    /// `BISECTOR_BASE_DEPTH`: number of heap ID bits used by the base triangle index.
    pub fn depth(&self) -> u32 {
        (self.triangles.len() as u32).next_power_of_two().trailing_zeros()
    }

    /// Heap ID of the root bisector of base triangle `index`.
    pub fn root_heap_id(&self, index: u32) -> u64 {
        (1u64 << self.depth()) + index as u64
    }

    /// The 8 faces of the octahedron in the octahedral map UV square [0, 1]^2 (the parameter
    /// space of the planet, see `compute_octahedron_pos_from_cbt_uv` in octahedron.wgsl).
    ///
    /// The square is cut in 4 quadrants around its center C. In each quadrant the diagonal
    /// joining the two edge midpoints (the equator) splits it into an inner face (apex C, upper
    /// hemisphere) and an outer face (apex: the square corner, lower hemisphere), twins along
    /// that diagonal. The square borders fold onto themselves: the legs of the outer faces are
    /// shared with the outer face of the next quadrant.
    ///
    /// ```text
    ///  NW ----- N ----- NE        faces 0..3: inner NE, NW, SW, SE
    ///   | 5   / | \   4 |         faces 4..7: outer NE, NW, SW, SE
    ///   |   /  1|0  \   |
    ///   W ----- C ----- E
    ///   |   \  2|3  /   |
    ///   | 6   \ | /   7 |
    ///  SW ----- S ----- SE
    /// ```
    pub fn octahedron() -> Self {
        let (c, e, n, w, s) = ([0.5, 0.5], [1.0, 0.5], [0.5, 1.0], [0.0, 0.5], [0.5, 0.0]);
        let (ne, nw, sw, se) = ([1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]);
        let tri = |v0, v1, v2| UvTriangle { v: [v0, v1, v2] };
        // All counter-clockwise in UV space, like the 2020 square root triangles.
        let triangles = vec![
            tri(n, c, e),   // 0 inner NE
            tri(w, c, n),   // 1 inner NW
            tri(s, c, w),   // 2 inner SW
            tri(e, c, s),   // 3 inner SE
            tri(e, ne, n),  // 4 outer NE
            tri(n, nw, w),  // 5 outer NW
            tri(w, sw, s),  // 6 outer SW
            tri(s, se, e),  // 7 outer SE
        ];
        // Inner faces turn counter-clockwise around C: (v0, v1) is shared with the next quadrant
        // counter-clockwise, (v1, v2) with the previous one. Outer faces: the other way round,
        // through the folded square border.
        let neighbors = (0..8u32)
            .map(|i| {
                let q = i % 4;
                let (ccw, cw) = ((q + 1) % 4, (q + 3) % 4);
                if i < 4 {
                    Neighbors { prev: ccw, next: cw, twin: q + 4 }
                } else {
                    Neighbors { prev: cw + 4, next: ccw + 4, twin: q }
                }
            })
            .collect();
        Self { triangles, neighbors }
    }
}

/// The bisectors of a base mesh in a CBT-managed pool, and their conforming split and merge.
///
/// Per frame (see bisector_split.wgsl and bisector_merge.wgsl):
/// ```text
/// pass     encode_clear_commands
/// merge    pass: <classification: sets BISECTOR_REQUEST_SPLIT / _MERGE in commands()>
///               encode_merge_round   (propagate, merge decide, merge apply, CBT reduction)
///          pass: cbt().encode_update
/// repeat   pass: <classification>
///               encode_split_round   (propagate, decide, allocate, link, CBT reduction)
///          pass: cbt().encode_update
/// ```
pub struct BisectorPool {
    cbt: Cbt,
    bisectors: wgpu::Buffer,
    base_mesh: wgpu::Buffer,
    commands: wgpu::Buffer,
    children: wgpu::Buffer,
    base_depth: u32,

    split_layout: wgpu::BindGroupLayout,
    split_bind_group: wgpu::BindGroup,
    kernels: BisectorKernels,
}

/// The split / merge kernels (bisector_split.wgsl, bisector_merge.wgsl).
struct BisectorKernels {
    clear_commands: wgpu::ComputePipeline,
    propagate: wgpu::ComputePipeline,
    decide: wgpu::ComputePipeline,
    allocate: wgpu::ComputePipeline,
    link: wgpu::ComputePipeline,
    merge_decide: wgpu::ComputePipeline,
    merge_apply: wgpu::ComputePipeline,
}

/// The pipelines of a [`BisectorPool`] and its CBT, rebuilt by a shader reload
/// ([`BisectorPool::create_pipelines`]).
pub struct BisectorPipelines {
    cbt: CbtPipelines,
    kernels: BisectorKernels,
}

impl BisectorPool {
    /// Pool of `2^depth` bisectors, initialized with the root bisectors of `mesh`: base triangle
    /// `i` in slot `i`. The tree counts and the slot cache are valid after the first
    /// [`Cbt::encode_reduction`] + [`Cbt::encode_update`].
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, depth: u32, mesh: &BaseMesh) -> Self {
        Self::with_shaders(device, queue, &ShaderLibrary::embedded(), label, depth, mesh)
    }

    /// [`BisectorPool::new`] with the shader sources of `shaders`.
    pub fn with_shaders(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shaders: &ShaderLibrary,
        label: &str,
        depth: u32,
        mesh: &BaseMesh,
    ) -> Self {
        let count = mesh.triangles.len() as u32;
        assert_eq!(mesh.neighbors.len() as u32, count);
        let cbt = Cbt::with_shaders(device, shaders, label, depth);
        assert!(count <= cbt.capacity(), "base mesh larger than the pool");

        let bisectors = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::bisectors")),
            size: cbt.capacity() as u64 * size_of::<Bisector>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let roots: Vec<Bisector> = (0..count)
            .map(|i| {
                let heap_id = mesh.root_heap_id(i);
                let n = mesh.neighbors[i as usize];
                Bisector {
                    heap_id: [heap_id as u32, (heap_id >> 32) as u32],
                    next: n.next,
                    prev: n.prev,
                    twin: n.twin,
                    flags: 0,
                }
            })
            .collect();
        queue.write_buffer(&bisectors, 0, bytemuck::cast_slice(&roots));
        cbt.write_bits(queue, 0..count);

        let base_mesh = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{label}::base_mesh")),
                contents: bytemuck::cast_slice(&mesh.triangles),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let per_slot = |name: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}::{name}")),
                size: cbt.capacity() as u64 * size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let commands = per_slot("commands", 4);
        let children = per_slot("children", 8);

        // ------------------------------------------------------------------ Split kernels
        let base_depth = mesh.depth();
        let layout = gpu::bind_group_layout(
            device,
            "BisectorSplitLayout",
            &[
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)), // heap
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(true)),  // slots
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)), // allocator
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)), // bisectors
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)), // commands
                (wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)), // children
            ],
        );
        let split_bind_group = gpu::bind_group(
            device,
            "BisectorSplitSet",
            &layout,
            &[
                cbt.heap().as_entire_binding(),
                cbt.slots().as_entire_binding(),
                cbt.allocator().as_entire_binding(),
                bisectors.as_entire_binding(),
                commands.as_entire_binding(),
                children.as_entire_binding(),
            ],
        );
        let defines = format!("{}\nconst BISECTOR_BASE_DEPTH: u32 = {base_depth}u;", cbt.defines());
        let kernels = Self::build_kernels(device, shaders, &defines, &layout).unwrap_or_else(|e| panic!("{e}"));

        let pool = Self {
            kernels,
            split_layout: layout,
            split_bind_group,
            cbt,
            bisectors,
            base_mesh,
            commands,
            children,
            base_depth,
        };

        // Initial tree counts and slot cache, so that the first frame sees the base mesh.
        let mut encoder = device.create_command_encoder(&Default::default());
        pool.cbt.encode_reduction(&mut encoder.begin_compute_pass(&Default::default()));
        pool.cbt.encode_update(&mut encoder.begin_compute_pass(&Default::default()));
        queue.submit([encoder.finish()]);
        pool
    }

    fn build_kernels(
        device: &wgpu::Device,
        shaders: &ShaderLibrary,
        defines: &str,
        layout: &wgpu::BindGroupLayout,
    ) -> Result<BisectorKernels, String> {
        let module = gpu::try_create_shader(
            device,
            shaders,
            "bisector-split",
            &[SHADER_CBT, SHADER_CBT_ALLOCATOR, SHADER_BISECTOR, SHADER_BISECTOR_SPLIT, SHADER_BISECTOR_MERGE],
            defines,
        )?;
        let pipeline = |entry: &str| gpu::compute_pipeline(device, entry, layout, &module, entry);
        Ok(BisectorKernels {
            clear_commands: pipeline("bisector_clear_commands"),
            propagate: pipeline("bisector_propagate"),
            decide: pipeline("bisector_decide"),
            allocate: pipeline("bisector_allocate"),
            link: pipeline("bisector_link"),
            merge_decide: pipeline("bisector_merge_decide"),
            merge_apply: pipeline("bisector_merge_apply"),
        })
    }

    /// New pipelines (the pool's and its CBT's) from the current sources of `shaders`, for
    /// [`BisectorPool::set_pipelines`].
    pub fn create_pipelines(&self, device: &wgpu::Device, shaders: &ShaderLibrary) -> Result<BisectorPipelines, String> {
        Ok(BisectorPipelines {
            cbt: self.cbt.create_pipelines(device, shaders)?,
            kernels: Self::build_kernels(device, shaders, &self.defines(), &self.split_layout)?,
        })
    }

    pub fn set_pipelines(&mut self, pipelines: BisectorPipelines) {
        self.cbt.set_pipelines(pipelines.cbt);
        self.kernels = pipelines.kernels;
    }

    /// Per-slot `atomic<u32>` command bits (BISECTOR_REQUEST_SPLIT...), indexed by slot.
    pub fn commands(&self) -> &wgpu::Buffer {
        &self.commands
    }

    /// Clears the commands of the active slots. Once per frame, before the split rounds: the
    /// requests then accumulate over the rounds of the frame (propagated ones included).
    pub fn encode_clear_commands(&self, pass: &mut wgpu::ComputePass) {
        pass.set_bind_group(0, &self.split_bind_group, &[]);
        pass.set_pipeline(&self.kernels.clear_commands);
        pass.dispatch_workgroups_indirect(self.cbt.active_dispatch_args(), 0);
    }

    /// One split round over the requests in [`BisectorPool::commands`], then the CBT reduction.
    /// Encode `cbt().encode_update` in the next pass before another round or the rendering.
    pub fn encode_split_round(&self, pass: &mut wgpu::ComputePass) {
        pass.push_debug_group("Bisectors::split");
        pass.set_bind_group(0, &self.split_bind_group, &[]);
        for pipeline in [&self.kernels.propagate, &self.kernels.decide, &self.kernels.allocate, &self.kernels.link] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups_indirect(self.cbt.active_dispatch_args(), 0);
        }
        pass.pop_debug_group();
        self.cbt.encode_reduction(pass);
    }

    /// One merge round over the requests in [`BisectorPool::commands`], then the CBT reduction.
    /// Encode `cbt().encode_update` in the next pass. Run it before the split rounds of the
    /// frame: the split requests (and their propagation) block the merges that they would undo.
    pub fn encode_merge_round(&self, pass: &mut wgpu::ComputePass) {
        pass.push_debug_group("Bisectors::merge");
        pass.set_bind_group(0, &self.split_bind_group, &[]);
        for pipeline in [&self.kernels.propagate, &self.kernels.merge_decide, &self.kernels.merge_apply] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups_indirect(self.cbt.active_dispatch_args(), 0);
        }
        pass.pop_debug_group();
        self.cbt.encode_reduction(pass);
    }

    pub fn cbt(&self) -> &Cbt {
        &self.cbt
    }

    /// `array<Bisector>`, indexed by slot.
    pub fn bisectors(&self) -> &wgpu::Buffer {
        &self.bisectors
    }

    /// `array<UvTriangle>`, indexed by base triangle.
    pub fn base_mesh(&self) -> &wgpu::Buffer {
        &self.base_mesh
    }

    /// GPU memory of the pool (CBT, slot cache and bisectors), in bytes.
    pub fn memory_size(&self) -> u64 {
        self.cbt.memory_size()
            + self.bisectors.size()
            + self.base_mesh.size()
            + self.commands.size()
            + self.children.size()
    }

    /// WGSL constants for modules including cbt.wgsl and bisector.wgsl.
    pub fn defines(&self) -> String {
        format!("{}\nconst BISECTOR_BASE_DEPTH: u32 = {}u;", self.cbt.defines(), self.base_depth)
    }
}

/// CPU reference of `bisector_decode_triangle` (bisector.wgsl), in f64.
pub fn decode_triangle(base: &UvTriangle, base_depth: u32, heap_id: u64) -> [[f64; 2]; 3] {
    let [v0, v1, v2] = decode_bisection_frame(base, base_depth, heap_id);
    if (63 - heap_id.leading_zeros() - base_depth) % 2 == 1 { [v2, v1, v0] } else { [v0, v1, v2] }
}

/// The bisector's vertices *before* the winding fix-up: the frame its neighbor slots refer to
/// (prev: (v0, v1), next: (v1, v2), twin: (v2, v0)).
pub fn decode_bisection_frame(base: &UvTriangle, base_depth: u32, heap_id: u64) -> [[f64; 2]; 3] {
    let depth = 63 - heap_id.leading_zeros() - base_depth;
    let f = |v: [f32; 2]| [v[0] as f64, v[1] as f64];
    let (mut v0, mut v1, mut v2) = (f(base.v[0]), f(base.v[1]), f(base.v[2]));
    for i in (0..depth).rev() {
        let m = [0.5 * (v0[0] + v2[0]), 0.5 * (v0[1] + v2[1])];
        if (heap_id >> i) & 1 == 0 {
            (v1, v2) = (m, v1);
        } else {
            (v0, v1) = (v1, m);
        }
    }
    [v0, v1, v2]
}

#[cfg(test)]
mod tests;
