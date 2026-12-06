//! GPU tests of the CBT pool manager. They need a Vulkan adapter and are skipped (with a
//! message) when none is available.

use super::*;

// ---------------------------------------------------------------------------- Harness

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    })) {
        Ok(adapter) => adapter,
        Err(err) => {
            eprintln!("skipping GPU test: no Vulkan adapter ({err})");
            return None;
        }
    };
    let adapter_limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("TestDevice"),
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .expect("request_device");
    Some(Gpu { device, queue })
}

impl Gpu {
    fn submit(&self, encode: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encode(&mut encoder);
        self.queue.submit([encoder.finish()]);
    }

    fn reduce(&self, cbt: &Cbt) {
        self.submit(|encoder| cbt.encode_reduction(&mut encoder.begin_compute_pass(&Default::default())));
    }

    fn reduce_and_update(&self, cbt: &Cbt) {
        self.submit(|encoder| {
            cbt.encode_reduction(&mut encoder.begin_compute_pass(&Default::default()));
            cbt.encode_update(&mut encoder.begin_compute_pass(&Default::default()));
        });
    }

    fn read_u32(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback"),
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.submit(|encoder| encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size()));
        staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("map_async"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let data = staging.slice(..).get_mapped_range().expect("mapped range");
        bytemuck::cast_slice(&data).to_vec()
    }

    fn allocator(&self, cbt: &Cbt) -> Allocator {
        let raw = self.read_u32(cbt.allocator());
        Allocator { cursor: raw[0], free: raw[1] as i32, active_count: raw[2] }
    }
}

#[derive(Debug, PartialEq)]
struct Allocator {
    cursor: u32,
    free: i32,
    active_count: u32,
}

/// Deterministic xorshift, so failures reproduce.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// Random subset of [0, capacity), each slot with probability `percent`%.
    fn bits(&mut self, capacity: u32, percent: u32) -> Vec<u32> {
        (0..capacity).filter(|_| self.next() % 100 < percent).collect()
    }
}

/// CPU reference: full heap of a tree with the given set leaves.
fn reference_heap(depth: u32, set: &[u32]) -> Vec<u32> {
    let capacity = 1usize << depth;
    let mut heap = vec![0u32; 2 * capacity];
    for &slot in set {
        heap[capacity + slot as usize] = 1;
    }
    for i in (1..capacity).rev() {
        heap[i] = heap[2 * i] + heap[2 * i + 1];
    }
    heap
}

// ---------------------------------------------------------------------------- Tests

#[test]
fn fold_dispatch_stays_in_limits() {
    assert_eq!(fold_dispatch(0), (0, 1));
    assert_eq!(fold_dispatch(1), (1, 1));
    assert_eq!(fold_dispatch(65535), (65535, 1));
    assert_eq!(fold_dispatch(65536), (65535, 2));
    let (x, y) = fold_dispatch(1 << 22);
    assert!(x <= MAX_WORKGROUPS_PER_DIMENSION && y <= MAX_WORKGROUPS_PER_DIMENSION);
    assert!(x as u64 * y as u64 >= 1 << 22);
}

#[test]
fn reduction_matches_cpu() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng(0x1234_5678);
    // Covers a partial last reduction pass (depth not multiple of 8) and the multi-pass case.
    for depth in [1, 2, 3, 7, 8, 9, 13, 16, 17, 20] {
        for percent in [0, 3, 50, 100] {
            let cbt = Cbt::new(&gpu.device, "test", depth);
            let set = rng.bits(cbt.capacity(), percent);
            cbt.write_bitfield(&gpu.queue, set.iter().copied());
            gpu.reduce(&cbt);
            let heap = gpu.read_u32(cbt.heap());
            let expected = reference_heap(depth, &set);
            assert_eq!(heap[1..], expected[1..], "depth {depth}, {percent}%");
        }
    }
}

#[test]
fn update_caches_slot_lists() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Rng(0xCAFE_F00D);
    for depth in [1, 4, 10, 15] {
        for percent in [0, 30, 100] {
            let cbt = Cbt::new(&gpu.device, "test", depth);
            let set = rng.bits(cbt.capacity(), percent);
            cbt.write_bitfield(&gpu.queue, set.iter().copied());
            gpu.reduce_and_update(&cbt);

            let count = set.len() as u32;
            let free: Vec<u32> = (0..cbt.capacity()).filter(|s| set.binary_search(s).is_err()).collect();
            let slots = gpu.read_u32(cbt.slots());
            assert_eq!(slots[..set.len()], set[..], "active list, depth {depth}, {percent}%");
            assert_eq!(slots[set.len()..], free[..], "free list, depth {depth}, {percent}%");

            assert_eq!(
                gpu.allocator(&cbt),
                Allocator { cursor: 0, free: (cbt.capacity() - count) as i32, active_count: count }
            );
            let args = gpu.read_u32(cbt.active_dispatch_args());
            let (x, y) = fold_dispatch(count.div_ceil(ACTIVE_GROUP_SIZE));
            assert_eq!(args, [x, y, 1], "depth {depth}, {percent}%");
        }
    }
}

/// Above 2^24 slots the cache dispatch needs more than 65535 workgroups: it must fold in 2D.
#[test]
fn update_folds_large_dispatch() {
    let Some(gpu) = gpu() else { return };
    let depth = 24;
    if Cbt::heap_size_for_depth(depth) > gpu.device.limits().max_storage_buffer_binding_size as u64 {
        eprintln!("skipping: depth {depth} exceeds the device storage binding size");
        return;
    }
    let cbt = Cbt::new(&gpu.device, "test", depth);
    let last = cbt.capacity() - 1;
    let set = [0, 1, 12345, last - 1, last];
    cbt.write_bits(&gpu.queue, set);
    gpu.reduce_and_update(&cbt);

    let slots = gpu.read_u32(cbt.slots());
    assert_eq!(slots[..5], set);
    // Free list: 2..12344 then 12346..last-2. Check both ends and the last workgroups.
    assert_eq!(slots[5..8], [2, 3, 4]);
    assert_eq!(slots[last as usize], last - 2);
    assert_eq!(slots[last as usize - 1], last - 3);
    assert_eq!(gpu.allocator(&cbt).active_count, 5);
}

// Test kernels: allocate one slot per thread, release every other active slot.
const SHADER_TEST_KERNELS: &str = r#"
@group(0) @binding(0) var<storage, read_write> u_heap: array<u32>;
@group(0) @binding(1) var<storage, read_write> u_cbt_slots: array<u32>;
@group(0) @binding(2) var<storage, read_write> u_cbt_allocator: CbtAllocator;
@group(0) @binding(3) var<storage, read_write> u_out: array<u32>;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }
fn heap_write(index: u32, value: u32) { u_heap[index] = value; }

const NONE: u32 = 0xFFFFFFFFu;

// One thread per request (arrayLength(u_out) requests), 1D dispatch.
@compute @workgroup_size(64)
fn allocate_one(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let request = global_id.x;
    if (request >= arrayLength(&u_out)) {
        return;
    }
    if (cbt_reserve(1u)) {
        u_out[request] = cbt_allocate();
    } else {
        u_out[request] = NONE;
    }
}

// One thread per active slot, dispatched with `Cbt::active_dispatch_args`.
@compute @workgroup_size(64)
fn release_odd(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let thread = cbt_thread_index(global_id, num_workgroups, 64u);
    if (thread >= cbt_active_count()) {
        return;
    }
    let slot = cbt_active_slot(thread);
    if (slot % 2u == 1u) {
        cbt_release(slot);
    }
    u_out[thread] = slot;
}
"#;

struct TestKernels {
    layout: wgpu::BindGroupLayout,
    allocate: wgpu::ComputePipeline,
    release: wgpu::ComputePipeline,
}

impl TestKernels {
    fn new(device: &wgpu::Device, cbt: &Cbt) -> Self {
        let layout = gpu::bind_group_layout(
            device,
            "TestLayout",
            &[(wgpu::ShaderStages::COMPUTE, gpu::storage_binding(false)); 4],
        );
        let module = gpu::create_checked_shader(device, "cbt-test", || {
            gpu::create_shader(device, "cbt-test", &[SHADER_CBT, SHADER_CBT_ALLOCATOR, SHADER_TEST_KERNELS], &cbt.defines())
        });
        Self {
            allocate: gpu::compute_pipeline(device, "TestAllocate", &layout, &module, "allocate_one"),
            release: gpu::compute_pipeline(device, "TestRelease", &layout, &module, "release_odd"),
            layout,
        }
    }

    fn bind_group(&self, device: &wgpu::Device, cbt: &Cbt, out: &wgpu::Buffer) -> wgpu::BindGroup {
        gpu::bind_group(
            device,
            "TestSet",
            &self.layout,
            &[
                cbt.heap().as_entire_binding(),
                cbt.slots().as_entire_binding(),
                cbt.allocator().as_entire_binding(),
                out.as_entire_binding(),
            ],
        )
    }
}

fn out_buffer(device: &wgpu::Device, count: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("TestOut"),
        size: count as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

#[test]
fn allocate_and_release() {
    let Some(gpu) = gpu() else { return };
    let device = &gpu.device;
    let mut rng = Rng(0xDEAD_BEEF);
    let depth = 12;
    let cbt = Cbt::new(device, "test", depth);
    let capacity = cbt.capacity();
    let kernels = TestKernels::new(device, &cbt);

    let initial = rng.bits(capacity, 40);
    cbt.write_bitfield(&gpu.queue, initial.iter().copied());
    gpu.reduce_and_update(&cbt);
    let free_count = capacity - initial.len() as u32;

    // ---- Over-subscribed allocation: more requests than free slots.
    let requests = free_count + 1000;
    let out = out_buffer(device, requests);
    let bind_group = kernels.bind_group(device, &cbt, &out);
    gpu.submit(|encoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&kernels.allocate);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(requests.div_ceil(64), 1, 1);
    });
    let results = gpu.read_u32(&out);
    let mut allocated: Vec<u32> = results.iter().copied().filter(|&s| s != u32::MAX).collect();
    assert_eq!(allocated.len() as u32, free_count, "every free slot is handed out exactly once");
    allocated.sort_unstable();
    allocated.dedup();
    assert_eq!(allocated.len() as u32, free_count, "allocated slots are unique");
    assert!(allocated.iter().all(|s| initial.binary_search(s).is_err()), "only free slots are allocated");
    let state = gpu.allocator(&cbt);
    assert_eq!((state.cursor, state.free), (free_count, 0));

    // Counts are stale until the next reduction, then the pool is full.
    gpu.reduce_and_update(&cbt);
    assert_eq!(gpu.read_u32(cbt.heap())[1], capacity);
    assert_eq!(gpu.allocator(&cbt), Allocator { cursor: 0, free: 0, active_count: capacity });

    // ---- Release through the indirect "one thread per active slot" dispatch.
    let out = out_buffer(device, capacity);
    let bind_group = kernels.bind_group(device, &cbt, &out);
    gpu.submit(|encoder| {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&kernels.release);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups_indirect(cbt.active_dispatch_args(), 0);
    });
    let visited = gpu.read_u32(&out);
    assert_eq!(visited, (0..capacity).collect::<Vec<_>>(), "each active slot visited once");

    gpu.reduce_and_update(&cbt);
    let half = capacity / 2;
    assert_eq!(gpu.allocator(&cbt), Allocator { cursor: 0, free: half as i32, active_count: half });
    let slots = gpu.read_u32(cbt.slots());
    assert!(slots[..half as usize].iter().all(|s| s % 2 == 0));
    assert!(slots[half as usize..].iter().all(|s| s % 2 == 1));
}
