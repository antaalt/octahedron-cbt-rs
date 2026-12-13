use egui_wgpu::ScreenDescriptor;
use glam::Vec3;
use winit::event::WindowEvent;
use winit::window::Window;

use crate::renderer::{
    BISECTOR_MAXIMUM_DEPTH, BISECTOR_POOL_DEPTH, CBT_MAXIMUM_DEPTH, CBT_MINIMUM_DEPTH, DEBUG_FLAG_WIREFRAME, OCT_DEBUG_MODES, SHADING_DEBUG_MODES,
    Settings, Tessellation,
};

/// Frame statistics displayed in the panel.
pub struct FrameStats {
    pub frame_time_ms: f64,
    pub triangle_count: u32,
    /// Compiler messages of the last failed shader reload.
    pub shader_error: Option<String>,
}

/// Output of one UI pass, ready to be painted.
pub struct GuiFrame {
    primitives: Vec<egui::ClippedPrimitive>,
    screen: ScreenDescriptor,
}

pub struct Gui {
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    /// Textures egui released, freed after the next paint (they may still be in use until then).
    pending_free: Vec<egui::TextureId>,
}

impl Gui {
    pub fn new(window: &Window, device: &wgpu::Device, output_format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        let state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let renderer = egui_wgpu::Renderer::new(device, output_format, Default::default());
        Self { ctx, state, renderer, pending_free: Vec::new() }
    }

    /// Feeds a window event to egui. Returns true when egui consumed it
    /// (the equivalent of ImGui's `WantCaptureMouse` / `WantCaptureKeyboard`).
    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        self.state.on_window_event(window, event).consumed
    }

    /// True while the pointer is over (or dragging) an egui window.
    pub fn wants_pointer(&self) -> bool {
        self.ctx.egui_wants_pointer_input() || self.ctx.egui_is_using_pointer()
    }

    /// Runs the UI code for this frame and uploads the texture changes right away, so they
    /// aren't lost if the frame ends up not being presented (occluded window...).
    pub fn run(
        &mut self,
        window: &Window,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &mut Settings,
        stats: &FrameStats,
    ) -> GuiFrame {
        let raw_input = self.state.take_egui_input(window);
        let mut output = self.ctx.run_pass(raw_input, |ctx| settings_window(ctx, settings, stats));
        self.state.handle_platform_output(window, output.platform_output);

        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(device, queue, *id, delta);
            }
        }
        self.pending_free.extend(output.textures_delta.free.drain());
        output.textures_delta.clear();

        let size = window.inner_size();
        GuiFrame {
            primitives: self.ctx.tessellate(output.shapes, output.pixels_per_point),
            screen: ScreenDescriptor {
                size_in_pixels: [size.width, size.height],
                pixels_per_point: output.pixels_per_point,
            },
        }
    }

    /// Records the overlay on top of `target` (loads, doesn't clear).
    pub fn paint(
        &mut self,
        frame: GuiFrame,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        let extra_commands =
            self.renderer
                .update_buffers(device, queue, encoder, &frame.primitives, &frame.screen);
        // Recorded in the same encoder; egui only returns extra buffers for paint callbacks.
        debug_assert!(extra_commands.is_empty());

        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.renderer.render(&mut pass, &frame.primitives, &frame.screen);
        }

        for id in self.pending_free.drain(..) {
            self.renderer.free_texture(&id);
        }
    }
}

fn settings_window(ctx: &egui::Context, settings: &mut Settings, stats: &FrameStats) {
    egui::Window::new("CBT").show(ctx, |ui| {
        ui.label(format!(
            "{:.3} ms/frame ({:.1} FPS)",
            stats.frame_time_ms,
            1000.0 / stats.frame_time_ms
        ));

        if let Some(error) = &stats.shader_error {
            ui.separator();
            ui.colored_label(egui::Color32::LIGHT_RED, "Shader reload failed (previous shaders kept):");
            ui.label(egui::RichText::new(error).monospace().small());
        }

        ui.separator();
        ui.label("Tessellation");
        ui.radio_value(&mut settings.tessellation, Tessellation::Leb2020, "CBT 2020 (square LEB)");
        ui.radio_value(&mut settings.tessellation, Tessellation::Bisector2024, "CBT 2024 (bisectors)");
        if settings.tessellation == Tessellation::Bisector2024 {
            ui.add(egui::Slider::new(&mut settings.split_rounds, 1..=16).text("Split rounds per frame"));
        }

        ui.separator();
        ui.label(format!("Triangle count {}", stats.triangle_count));
        // This target area should be screen dependant and not an arbitrary value.
        ui.add(egui::Slider::new(&mut settings.pixel_per_triangle, 10.0..=1000.0).text("Pixel per triangle"));
        match settings.tessellation {
            Tessellation::Leb2020 => {
                ui.add(
                    egui::Slider::new(&mut settings.max_depth, CBT_MINIMUM_DEPTH..=CBT_MAXIMUM_DEPTH)
                        .text("Maximum depth per triangle"),
                );
                ui.label(format!("Heap size: {} bytes", (1u64 << (settings.max_depth + 1)) * 4));
            }
            Tessellation::Bisector2024 => {
                ui.add(
                    egui::Slider::new(&mut settings.bisector_max_depth, CBT_MINIMUM_DEPTH..=BISECTOR_MAXIMUM_DEPTH)
                        .text("Maximum depth per triangle"),
                );
                ui.label(format!("Pool: {} bisectors", 1u32 << BISECTOR_POOL_DEPTH));
            }
        }

        ui.separator();
        ui.label("Oct debug mode");
        for (mode, name) in OCT_DEBUG_MODES.iter().enumerate() {
            ui.radio_value(&mut settings.oct_debug_mode, mode as u32, *name);
        }

        ui.separator();
        if ui
            .add(egui::Slider::new(&mut settings.sun_dir_ratio, 0.0..=1.0).text("Sun direction"))
            .changed()
        {
            settings.sun_dir = Vec3::new(0.0, 0.5, 0.5)
                .lerp(Vec3::new(0.5, 0.5, 0.0), settings.sun_dir_ratio)
                .normalize();
        }

        ui.separator();
        ui.label("Debug mode");
        for (mode, name) in SHADING_DEBUG_MODES.iter().enumerate() {
            ui.radio_value(&mut settings.shading_debug_mode, mode as u32, *name);
        }

        ui.separator();
        ui.label("Debug flag");
        let mut wireframe = settings.debug_flag & DEBUG_FLAG_WIREFRAME != 0;
        if ui.checkbox(&mut wireframe, "Wireframe").changed() {
            settings.debug_flag ^= DEBUG_FLAG_WIREFRAME;
        }

        ui.separator();
        ui.label("Debug CBT");
        ui.checkbox(&mut settings.step_by_step, "Step by step");
        if settings.step_by_step && ui.button("Step").clicked() {
            settings.step_requested = true;
        }
        ui.checkbox(&mut settings.merge_enabled, "Enable merge");
        ui.checkbox(&mut settings.split_enabled, "Enable split");
    });
}
