//! Concurrent binary tree (CBT) used as a GPU memory pool manager, as in CBT 2024
//! (Benyoub & Dupuy, "Concurrent Binary Trees for Large-Scale Game Components").
//! See docs/cbt-2024-port.md.
//!
//! A CBT of depth `D` tracks `2^D` slots: the deepest level of the tree is a bitfield
//! (1 = allocated), the other nodes count the set bits below them. Per frame:
//!
//! 1. [`Cbt::encode_reduction`]: sum reduction of the bitfield up to the root.
//! 2. [`Cbt::encode_update`]: caches the allocated / free slot lists and resets the allocator.
//!    In its own compute pass, because it writes [`Cbt::active_dispatch_args`] which later
//!    passes use as indirect dispatch arguments.
//! 3. Client kernels (later passes): one thread per allocated slot via
//!    [`Cbt::active_dispatch_args`], allocation / release through `cbt_allocator.wgsl`.
//!
//! Shader side: modules include [`SHADER_CBT`] (+ [`SHADER_CBT_ALLOCATOR`] to allocate) and
//! get the depth from [`Cbt::defines`].

use crate::gpu;

pub const SHADER_CBT: &str = include_str!("../shaders/cbt.wgsl");
pub const SHADER_CBT_ALLOCATOR: &str = include_str!("../shaders/2024/cbt_allocator.wgsl");
const SHADER_CBT_REDUCTION: &str = include_str!("../shaders/cbt_reduction.wgsl");
const SHADER_CBT_UPDATE: &str = include_str!("../shaders/2024/cbt_update.wgsl");

/// Workgroup size client kernels must use with [`Cbt::active_dispatch_args`]
/// (`CBT_ACTIVE_GROUP_SIZE` in cbt.wgsl).
pub const ACTIVE_GROUP_SIZE: u32 = 64;

// Must match cbt_reduction.wgsl / cbt_update.wgsl
const REDUCTION_GROUP_BIT: u32 = 8;
const REDUCTION_GROUP_SIZE: u32 = 1 << REDUCTION_GROUP_BIT;
const UPDATE_GROUP_SIZE: u32 = 256;
const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65535;

/// Size of `CbtAllocator` in cbt.wgsl.
const ALLOCATOR_SIZE: u64 = 16;

pub struct Cbt {
    depth: u32,
    heap: wgpu::Buffer,
    slots: wgpu::Buffer,
    allocator: wgpu::Buffer,
    active_dispatch: wgpu::Buffer,

    reduction_pipeline: wgpu::ComputePipeline,
    reduction_bind_group: wgpu::BindGroup,
    reduction_stride: u32,
    cache_pipeline: wgpu::ComputePipeline,
    reset_pipeline: wgpu::ComputePipeline,
    update_bind_group: wgpu::BindGroup,
}

impl Cbt {
    /// Creates an empty CBT (all slots free) with `2^depth` slots.
    pub fn new(device: &wgpu::Device, label: &str, depth: u32) -> Self {
        assert!((1..=30).contains(&depth), "CBT depth must be in [1, 30], got {depth}");
        let heap_size = Self::heap_size_for_depth(depth);
        let limits = device.limits();
        assert!(
            heap_size <= limits.max_storage_buffer_binding_size as u64 && heap_size <= limits.max_buffer_size,
            "CBT of depth {depth} ({heap_size} bytes) exceeds the device buffer limits"
        );
        let capacity = 1u64 << depth;

        // wgpu zero-initializes buffers: every slot starts free.
        let buffer = |name: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}::{name}")),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let heap = buffer("heap", heap_size, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let slots = buffer("slots", capacity * 4, U::STORAGE | U::COPY_SRC);
        let allocator = buffer("allocator", ALLOCATOR_SIZE, U::STORAGE | U::COPY_SRC);
        let active_dispatch = buffer("active_dispatch", 12, U::STORAGE | U::INDIRECT | U::COPY_SRC);

        let defines = format!("const CBT_DEPTH: u32 = {depth}u;");
        use wgpu::ShaderStages as S;

        // ------------------------------------------------------------------ Reduction
        // One uniform slot per reduction pass, selected with a dynamic offset.
        let reduction_stride = limits.min_uniform_buffer_offset_alignment;
        let pass_count = depth.div_ceil(REDUCTION_GROUP_BIT);
        let mut params = vec![0u8; (reduction_stride * pass_count) as usize];
        for i_pass in 0..pass_count {
            let start = (i_pass * reduction_stride) as usize;
            params[start..start + 4].copy_from_slice(&(depth - i_pass * REDUCTION_GROUP_BIT).to_ne_bytes());
        }
        let params_buffer = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{label}::reduction_params")),
                contents: &params,
                usage: U::UNIFORM,
            })
        };
        let reduction_layout = gpu::bind_group_layout(
            device,
            "CbtReductionLayout",
            &[(S::COMPUTE, gpu::storage_binding(false)), (S::COMPUTE, gpu::uniform_binding(true))],
        );
        let reduction_module =
            gpu::create_shader(device, "cbt-reduction", &[SHADER_CBT, SHADER_CBT_REDUCTION], &defines);
        let reduction_pipeline =
            gpu::compute_pipeline(device, "CbtReduction", &reduction_layout, &reduction_module, "cbt_heap_reduction");
        let reduction_bind_group = gpu::bind_group(
            device,
            "CbtReductionSet",
            &reduction_layout,
            &[
                heap.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            ],
        );

        // ------------------------------------------------------------------ Update
        let update_layout = gpu::bind_group_layout(
            device,
            "CbtUpdateLayout",
            &[
                (S::COMPUTE, gpu::storage_binding(true)),  // heap
                (S::COMPUTE, gpu::storage_binding(false)), // slots
                (S::COMPUTE, gpu::storage_binding(false)), // allocator
                (S::COMPUTE, gpu::storage_binding(false)), // active dispatch
            ],
        );
        let update_module = gpu::create_shader(device, "cbt-update", &[SHADER_CBT, SHADER_CBT_UPDATE], &defines);
        let cache_pipeline =
            gpu::compute_pipeline(device, "CbtCacheSlots", &update_layout, &update_module, "cbt_cache_slots");
        let reset_pipeline =
            gpu::compute_pipeline(device, "CbtResetAllocator", &update_layout, &update_module, "cbt_reset_allocator");
        let update_bind_group = gpu::bind_group(
            device,
            "CbtUpdateSet",
            &update_layout,
            &[
                heap.as_entire_binding(),
                slots.as_entire_binding(),
                allocator.as_entire_binding(),
                active_dispatch.as_entire_binding(),
            ],
        );

        Self {
            depth,
            heap,
            slots,
            allocator,
            active_dispatch,
            reduction_pipeline,
            reduction_bind_group,
            reduction_stride,
            cache_pipeline,
            reset_pipeline,
            update_bind_group,
        }
    }

    /// Size in bytes of the heap of a CBT of depth `depth`: 2^(depth+1) u32 (index 0 unused).
    pub const fn heap_size_for_depth(depth: u32) -> u64 {
        (1u64 << (depth + 1)) * 4
    }

    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Number of slots.
    pub fn capacity(&self) -> u32 {
        1 << self.depth
    }

    /// GPU memory used by the CBT and its slot cache, in bytes.
    pub fn memory_size(&self) -> u64 {
        self.heap.size() + self.slots.size() + self.allocator.size() + self.active_dispatch.size()
    }

    /// WGSL constants to inject in modules including cbt.wgsl.
    pub fn defines(&self) -> String {
        format!("const CBT_DEPTH: u32 = {}u;", self.depth)
    }

    /// The tree: `array<u32>` of 2^(D+1) entries, leaf of slot s at 2^D + s.
    pub fn heap(&self) -> &wgpu::Buffer {
        &self.heap
    }

    /// Slot cache written by [`Cbt::encode_update`]: allocated slots then free slots.
    pub fn slots(&self) -> &wgpu::Buffer {
        &self.slots
    }

    /// `CbtAllocator` state.
    pub fn allocator(&self) -> &wgpu::Buffer {
        &self.allocator
    }

    /// Indirect dispatch arguments for one thread per allocated slot, in groups of
    /// [`ACTIVE_GROUP_SIZE`] (2D folded: use `cbt_thread_index`).
    pub fn active_dispatch_args(&self) -> &wgpu::Buffer {
        &self.active_dispatch
    }

    /// Sets the bits of a few `slots` from the CPU, one upload each (use
    /// [`Cbt::write_bitfield`] for many). Takes effect at the next [`Cbt::encode_reduction`].
    pub fn write_bits(&self, queue: &wgpu::Queue, slots: impl IntoIterator<Item = u32>) {
        for slot in slots {
            assert!(slot < self.capacity(), "slot {slot} out of range");
            let leaf = (1u64 << self.depth) + slot as u64;
            queue.write_buffer(&self.heap, leaf * 4, bytemuck::bytes_of(&1u32));
        }
    }

    /// Replaces the whole bitfield from the CPU in one upload: the slots of `set` become
    /// allocated, every other slot free. Takes effect at the next [`Cbt::encode_reduction`].
    pub fn write_bitfield(&self, queue: &wgpu::Queue, set: impl IntoIterator<Item = u32>) {
        let mut leaves = vec![0u32; self.capacity() as usize];
        for slot in set {
            assert!(slot < self.capacity(), "slot {slot} out of range");
            leaves[slot as usize] = 1;
        }
        queue.write_buffer(&self.heap, (1u64 << self.depth) * 4, bytemuck::cast_slice(&leaves));
    }

    /// Sum reduction of the bitfield up to the root. wgpu inserts the storage barriers
    /// between the dispatches of a pass.
    pub fn encode_reduction(&self, pass: &mut wgpu::ComputePass) {
        pass.push_debug_group("CBT::reduce");
        pass.set_pipeline(&self.reduction_pipeline);
        for i_pass in 0..self.depth.div_ceil(REDUCTION_GROUP_BIT) {
            let depth_to_reduce = self.depth - i_pass * REDUCTION_GROUP_BIT;
            pass.set_bind_group(0, &self.reduction_bind_group, &[i_pass * self.reduction_stride]);
            pass.dispatch_workgroups((1u32 << (depth_to_reduce - 1)).div_ceil(REDUCTION_GROUP_SIZE), 1, 1);
        }
        pass.pop_debug_group();
    }

    /// Caches the allocated / free slot lists and resets the allocator. Must follow a
    /// reduction. Encode it in its own pass: it writes [`Cbt::active_dispatch_args`].
    pub fn encode_update(&self, pass: &mut wgpu::ComputePass) {
        pass.push_debug_group("CBT::update");
        pass.set_bind_group(0, &self.update_bind_group, &[]);
        pass.set_pipeline(&self.cache_pipeline);
        let (x, y) = fold_dispatch(self.capacity().div_ceil(UPDATE_GROUP_SIZE));
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(&self.reset_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.pop_debug_group();
    }
}

/// Folds a 1D group count in 2D so no dimension exceeds the 65535 workgroups limit
/// (same as `cbt_dispatch_args` in cbt.wgsl).
pub fn fold_dispatch(group_count: u32) -> (u32, u32) {
    let x = group_count.min(MAX_WORKGROUPS_PER_DIMENSION);
    let y = if x > 0 { group_count.div_ceil(x) } else { 1 };
    (x, y)
}

#[cfg(test)]
mod tests;
