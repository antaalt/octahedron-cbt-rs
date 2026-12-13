//! Small wgpu helpers shared by the renderer, the CBT and the tests.

use std::borrow::Cow;

use crate::shader::{ShaderID, ShaderLibrary};

/// The source of a module made of several WGSL files, concatenated: `directives` (`enable ...;`)
/// first, as WGSL requires, then `defines` (injected constants, the equivalent of the C++
/// shader macros), then the files in order. Keeps the line each file starts at, to report
/// compiler messages as `file:line`.
pub struct ComposedSource {
    text: String,
    /// (first line, 1-based, path) of each part, in order.
    parts: Vec<(u32, &'static str)>,
}

impl ComposedSource {
    pub fn new(library: &ShaderLibrary, parts: &[ShaderID], defines: &str, directives: &str) -> Self {
        let mut text = format!("{directives}\n{defines}\n");
        let mut starts = Vec::with_capacity(parts.len());
        for part in parts {
            starts.push((text.matches('\n').count() as u32 + 1, part.path()));
            text.push_str(&library.source(*part));
            text.push('\n');
        }
        Self { text, parts: starts }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// `file:line` of a line of the composed text.
    pub fn locate(&self, line: u32) -> String {
        match self.parts.iter().rev().find(|(start, _)| *start <= line) {
            Some((start, path)) => format!("{path}:{}", line - start + 1),
            None => format!("<defines>:{line}"),
        }
    }
}

/// Creates a shader module with `create` (given the composed text) inside a validation error
/// scope. On error, returns the compiler messages located as `file:line:column`.
pub fn try_create_module(
    device: &wgpu::Device,
    label: &str,
    source: &ComposedSource,
    create: impl FnOnce(String) -> wgpu::ShaderModule,
) -> Result<wgpu::ShaderModule, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = create(source.text().to_owned());
    let error = pollster::block_on(scope.pop());
    let info = pollster::block_on(module.get_compilation_info());
    let mut errors = Vec::new();
    for message in &info.messages {
        let location = match message.location {
            Some(l) => format!("{}:{}", source.locate(l.line_number), l.line_position),
            None => "?".to_owned(),
        };
        let text = format!("{location}: {}", message.message.trim());
        match message.message_type {
            wgpu::CompilationMessageType::Error => errors.push(text),
            _ => log::warn!("shader '{label}' {text}"),
        }
    }
    match error {
        None => Ok(module),
        Some(error) if errors.is_empty() => Err(format!("shader '{label}': {error}")),
        Some(_) => Err(format!("shader '{label}':\n{}", errors.join("\n"))),
    }
}

/// Compiles a WGSL module made of `parts` read from `library`, see [`ComposedSource`].
pub fn try_create_shader(
    device: &wgpu::Device,
    library: &ShaderLibrary,
    label: &str,
    parts: &[ShaderID],
    defines: &str,
) -> Result<wgpu::ShaderModule, String> {
    let source = ComposedSource::new(library, parts, defines, "");
    try_create_module(device, label, &source, |text| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(text)),
        })
    })
}

/// [`try_create_shader`] from the embedded sources, panicking on errors (tests).
#[cfg(test)]
pub fn create_shader(device: &wgpu::Device, label: &str, parts: &[ShaderID], defines: &str) -> wgpu::ShaderModule {
    try_create_shader(device, &ShaderLibrary::embedded(), label, parts, defines).unwrap_or_else(|e| panic!("{e}"))
}

/// Runs `build` (pipeline creation) inside a validation error scope: errors that `build` doesn't
/// report itself (a pipeline that doesn't match its layout...) become an `Err` instead of
/// wgpu's uncaptured error handler, which panics.
pub fn try_build<T>(device: &wgpu::Device, build: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = build();
    let error = pollster::block_on(scope.pop());
    match (result, error) {
        (Ok(value), None) => Ok(value),
        (Err(message), _) => Err(message),
        (Ok(_), Some(error)) => Err(error.to_string()),
    }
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
