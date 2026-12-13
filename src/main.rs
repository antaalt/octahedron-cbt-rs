//! Octahedron planet tessellated with a concurrent binary tree (CBT) + longest edge bisection.

// Parts of the CBT 2024 API (allocation, neighbors) are only used by the tests until the
// split / merge kernels of steps 3 and 4.
#[allow(dead_code)]
mod bisector;
mod camera;
#[allow(dead_code)]
mod cbt;
mod gpu;
mod gui;
mod renderer;
#[cfg(test)]
mod test_gpu;
mod shader;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use camera::PlanetOrbitController;
use gui::{FrameStats, Gui};
use notify_debouncer_mini::notify::{RecommendedWatcher, RecursiveMode};
use notify_debouncer_mini::{DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer};
use renderer::{PLANET_RADIUS, Renderer, Settings};
use shader::ShaderLibrary;

/// How often the frame time shown in the UI is averaged.
const FRAME_TIME_REFRESH: Duration = Duration::from_millis(250);
/// Editors save in several steps (truncate + write, temp file + rename): wait for the last one.
const SHADER_WATCH_DEBOUNCE: Duration = Duration::from_millis(100);

/// Events sent to the event loop from other threads.
#[derive(Debug)]
enum UserEvent {
    /// WGSL files of `shaders/` changed on disk (from the file watcher thread).
    ShadersChanged(Vec<PathBuf>),
}

/// Watches `shaders/` and sends [`UserEvent::ShadersChanged`] through `proxy`. Watching stops
/// when the returned debouncer is dropped.
fn watch_shaders(proxy: EventLoopProxy<UserEvent>) -> notify_debouncer_mini::notify::Result<Debouncer<RecommendedWatcher>> {
    let mut debouncer = new_debouncer(SHADER_WATCH_DEBOUNCE, move |result: DebounceEventResult| {
        let paths = match result {
            Ok(DebouncedEventBatch::Events(events)) => {
                let paths: Vec<PathBuf> = events
                    .into_iter()
                    .map(|event| event.path)
                    .filter(|path| path.extension().is_some_and(|ext| ext == "wgsl"))
                    .collect();
                if paths.is_empty() {
                    return;
                }
                paths
            }
            // Missed events (Rescan...): the reload compares every loaded file anyway.
            Ok(_) => Vec::new(),
            Err(error) => {
                log::warn!("shader watcher: {error}");
                return;
            }
        };
        // Fails only once the event loop is gone.
        let _ = proxy.send_event(UserEvent::ShadersChanged(paths));
    })?;
    debouncer.watcher().watch(&shader::shaders_root(), RecursiveMode::Recursive)?;
    Ok(debouncer)
}

#[derive(Default)]
struct MouseState {
    left: bool,
    right: bool,
    cursor: Option<(f64, f64)>,
}

struct State {
    window: Arc<Window>,
    renderer: Renderer,
    gui: Gui,
    camera: PlanetOrbitController,
    settings: Settings,
    mouse: MouseState,
    last_frame: Instant,
    frame_count: u32,
    frame_time_accum: Duration,
    frame_time_ms: f64,
}

struct App {
    state: Option<State>,
    proxy: EventLoopProxy<UserEvent>,
    /// Shader file watcher, when the shaders are read from disk.
    shader_watcher: Option<Debouncer<RecommendedWatcher>>,
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Concurrent binary tree")
                        .with_inner_size(winit::dpi::PhysicalSize::new(1280, 720)),
                )
                .expect("failed to create window"),
        );
        // Naga only compiles WGSL mesh shaders for Vulkan (the C++ version was Vulkan only too).
        let mut instance_desc = wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            event_loop.owned_display_handle(),
        ));
        instance_desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(instance_desc);
        let shaders = ShaderLibrary::for_build();
        if shaders.is_from_disk() {
            match watch_shaders(self.proxy.clone()) {
                Ok(watcher) => {
                    log::info!("Shader hot reload: watching {} (F5 forces a reload)", shader::shaders_root().display());
                    self.shader_watcher = Some(watcher);
                }
                Err(error) => log::warn!("Shader hot reload disabled, can't watch the shaders: {error}"),
            }
        }
        let renderer = pollster::block_on(Renderer::new(window.clone(), instance, shaders));
        let gui = Gui::new(&window, renderer.device(), renderer.surface_format());

        let mut camera = PlanetOrbitController::new(PLANET_RADIUS);
        camera.set(Vec3::splat(-PLANET_RADIUS), Vec3::splat(PLANET_RADIUS));

        self.state = Some(State {
            window,
            renderer,
            gui,
            camera,
            settings: Settings {
                // `--cbt-2024`: start with the CBT 2024 bisector tessellation.
                tessellation: if std::env::args().any(|arg| arg == "--cbt-2024") {
                    renderer::Tessellation::Bisector2024
                } else {
                    renderer::Tessellation::Leb2020
                },
                ..Settings::default()
            },
            mouse: MouseState::default(),
            last_frame: Instant::now(),
            frame_count: 0,
            frame_time_accum: Duration::ZERO,
            frame_time_ms: 0.0,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };

        // egui gets the events first; the camera only gets what egui doesn't want
        // (the C++ version checked ImGui's WantCaptureMouse / WantCaptureKeyboard).
        let consumed_by_gui = state.gui.on_window_event(&state.window, &event);

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.renderer.resize(size.width, size.height),
            WindowEvent::KeyboardInput { event, .. } if !consumed_by_gui => {
                if event.state == ElementState::Pressed && !event.repeat {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                        PhysicalKey::Code(KeyCode::F5) => state.renderer.reload_shaders(true),
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state: button_state, button, .. } => {
                let pressed = button_state == ElementState::Pressed;
                // Start camera drags only outside the UI, but always release them.
                if pressed && (consumed_by_gui || state.gui.wants_pointer()) {
                    return;
                }
                match button {
                    MouseButton::Left => state.mouse.left = pressed,
                    MouseButton::Right => state.mouse.right = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((x, y)) = state.mouse.cursor {
                    let (dx, dy) = ((position.x - x) as f32, (position.y - y) as f32);
                    let (w, h) = (state.renderer.width() as f32, state.renderer.height() as f32);
                    if state.mouse.left {
                        state.camera.orbit(dx, dy, w, h);
                    }
                    if state.mouse.right {
                        state.camera.look(dx, dy, w, h);
                    }
                }
                state.mouse.cursor = Some((position.x, position.y));
            }
            WindowEvent::CursorLeft { .. } => state.mouse.cursor = None,
            WindowEvent::MouseWheel { delta, .. } if !consumed_by_gui && !state.gui.wants_pointer() => {
                let notches = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                state.camera.zoom(notches);
            }
            WindowEvent::RedrawRequested => state.frame(),
            _ => {}
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        let Some(state) = self.state.as_mut() else { return };
        match event {
            UserEvent::ShadersChanged(paths) => {
                // No paths: the watcher missed events, check every file.
                if !paths.is_empty() && !paths.iter().any(|path| state.renderer.uses_shader_file(path)) {
                    log::debug!("unused shader files changed: {paths:?}");
                    return;
                }
                // Compares the files with the loaded sources: an editor touching a file
                // without changing it doesn't rebuild anything.
                state.renderer.reload_shaders(false);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

impl State {
    fn frame(&mut self) {
        let now = Instant::now();
        self.frame_time_accum += now - self.last_frame;
        self.frame_count += 1;
        self.last_frame = now;
        if self.frame_time_accum >= FRAME_TIME_REFRESH {
            self.frame_time_ms = self.frame_time_accum.as_secs_f64() * 1000.0 / self.frame_count as f64;
            self.frame_count = 0;
            self.frame_time_accum = Duration::ZERO;
            log::debug!("{:.2} ms, {} triangles", self.frame_time_ms, self.renderer.node_count());
        }

        // UI first so its changes apply to this frame (as in the C++ onRender).
        let stats = FrameStats {
            frame_time_ms: self.frame_time_ms,
            triangle_count: self.renderer.node_count(),
            shader_error: self.renderer.shader_error().map(str::to_owned),
        };
        let gui_frame = self.gui.run(
            &self.window,
            self.renderer.device(),
            self.renderer.queue(),
            &mut self.settings,
            &stats,
        );

        let gui = &mut self.gui;
        self.renderer.render(self.camera.view(), &mut self.settings, |device, queue, encoder, target| {
            gui.paint(gui_frame, device, queue, encoder, target);
        });
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,rust_cbt=info")).init();
    let event_loop = EventLoop::<UserEvent>::with_user_event().build().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { state: None, proxy: event_loop.create_proxy(), shader_watcher: None };
    event_loop.run_app(&mut app).expect("event loop error");
}
