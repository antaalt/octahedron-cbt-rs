//! Small wgpu helpers shared by the renderer, the CBT and the tests.

use std::borrow::Cow;

/// Concatenates WGSL parts into one module source.
/// `directives` (`enable ...;`) must come first in a module, then `defines` (injected constants,
/// the equivalent of the C++ shader macros), then the parts in order.
pub fn shader_source(parts: &[&str], defines: &str, directives: &str) -> String {
    let mut source = format!("{directives}\n{defines}\n");
    for part in parts {
        source.push_str(part);
        source.push('\n');
    }
    source
}

/// Compiles a WGSL module made of `parts`, see [`shader_source`].
pub fn create_shader(device: &wgpu::Device, label: &str, parts: &[&str], defines: &str) -> wgpu::ShaderModule {
    create_checked_shader(device, label, || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source(parts, defines, ""))),
        })
    })
}

/// Creates a shader module and panics with the full compiler messages (line numbers refer to
/// the concatenated source) instead of wgpu's generic "parsing error".
pub fn create_checked_shader(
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

/// Compute pipeline with an explicit layout made of a single bind group.
pub fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub fn uniform_binding(has_dynamic_offset: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset,
        min_binding_size: None,
    }
}

pub fn storage_binding(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

/// Bind group layout whose binding numbers are the indices in `bindings`.
pub fn bind_group_layout(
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

/// Bind group whose binding numbers are the indices in `resources`.
pub fn bind_group(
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
