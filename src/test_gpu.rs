//! Headless GPU harness for the tests: a Vulkan device without surface, or `None` (the test
//! is then skipped) when the machine has no Vulkan adapter.

use crate::cbt::Cbt;


pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

pub fn gpu() -> Option<Gpu> {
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
    pub fn submit(&self, encode: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encode(&mut encoder);
        self.queue.submit([encoder.finish()]);
    }

    pub fn reduce(&self, cbt: &Cbt) {
        self.submit(|encoder| cbt.encode_reduction(&mut encoder.begin_compute_pass(&Default::default())));
    }

    pub fn reduce_and_update(&self, cbt: &Cbt) {
        self.submit(|encoder| {
            cbt.encode_reduction(&mut encoder.begin_compute_pass(&Default::default()));
            cbt.encode_update(&mut encoder.begin_compute_pass(&Default::default()));
        });
    }

    pub fn read_u32(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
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
}
