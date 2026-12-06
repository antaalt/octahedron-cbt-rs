//! Conventions: right handed, Z up.

use glam::{Mat4, Quat, Vec3};

/// The C++ controller scaled mouse deltas by the frame delta time, which makes the speed
/// depend on the frame rate. A fixed 60 Hz step is used instead.
const REFERENCE_DELTA_TIME: f32 = 1.0 / 60.0;
/// Fraction of the clamped altitude travelled per wheel notch.
const ZOOM_SPEED: f32 = 0.25;

pub struct PlanetOrbitController {
    planet_center: Vec3,
    position: Vec3,
    direction: Vec3,
    radius: f32,
}

impl PlanetOrbitController {
    pub fn new(radius: f32) -> Self {
        Self {
            planet_center: Vec3::ZERO,
            position: Vec3::ZERO,
            direction: Vec3::Y,
            radius,
        }
    }

    /// Frame a bounding box: same as `PlanetOrbitController::set`.
    pub fn set(&mut self, min: Vec3, max: Vec3) {
        self.planet_center = (min + max) * 0.5;
        self.position = max * 1.2;
        self.direction = (self.planet_center - self.position).normalize();
    }

    /// Left drag: orbit around the planet.
    pub fn orbit(&mut self, dx: f32, dy: f32, width: f32, height: f32) {
        let screen_ratio = width / height;
        let x_ratio = 1.0 / width * 100.0 * screen_ratio;
        let y_ratio = 1.0 / height * 100.0;
        let yaw = dx * x_ratio * REFERENCE_DELTA_TIME;
        let pitch = -dy * y_ratio * REFERENCE_DELTA_TIME;

        let up_camera = Vec3::Z;
        let forward_camera = (self.planet_center - self.position).normalize();
        let right_camera = forward_camera.cross(up_camera).normalize();

        let pitch_rot = Quat::from_axis_angle(right_camera, pitch);
        let yaw_rot = Quat::from_axis_angle(up_camera, yaw);
        self.position = pitch_rot * (self.position - self.planet_center) + self.planet_center;
        self.position = yaw_rot * (self.position - self.planet_center) + self.planet_center;
        self.direction = pitch_rot * (yaw_rot * self.direction);
    }

    /// Right drag: rotate the view direction in place.
    pub fn look(&mut self, dx: f32, dy: f32, width: f32, height: f32) {
        let screen_ratio = width / height;
        let x_ratio = 1.0 / width * 100.0 * screen_ratio;
        let y_ratio = 1.0 / height * 100.0;
        let yaw = dx * REFERENCE_DELTA_TIME * x_ratio;
        let pitch = dy * REFERENCE_DELTA_TIME * y_ratio;
        self.direction = Quat::from_axis_angle(Vec3::X, pitch) * (Quat::from_axis_angle(Vec3::Z, yaw) * self.direction);
    }

    /// Mouse wheel: move toward / away from the planet, slowing down near the surface.
    pub fn zoom(&mut self, notches: f32) {
        let zoom = notches * ZOOM_SPEED;
        let dir = (self.planet_center - self.position).normalize();
        let dist = self.planet_center.distance(self.position);
        let coeff = zoom * ((dist - self.radius).max(0.0) * 0.5).min(self.radius / 2.0);
        if dist - coeff > self.radius {
            self.position += dir * coeff;
        }
    }

    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.position, self.position + self.direction, Vec3::Z)
    }
}
