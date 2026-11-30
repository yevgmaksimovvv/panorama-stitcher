export function leveledView(RectilinearView, parameters, limiter, horizon) {
  if (!horizon || (!horizon.pitch && !horizon.roll)) {
    return new RectilinearView(parameters, limiter);
  }

  const radians = Math.PI / 180;
  const pitchOffset = horizon.pitch * radians, rollOffset = horizon.roll * radians;
  const cp = Math.cos(pitchOffset), sp = Math.sin(pitchOffset);
  const cr = Math.cos(rollOffset), sr = Math.sin(rollOffset);

  // These vectors use x right, y up, and z forward. This is the same
  // level-to-image rotation as Pannellum's horizon pitch and roll.
  const rotate = ([x, y, z]) => [
    cr * x - sr * y,
    cp * (sr * x + cr * y) - sp * z,
    sp * (sr * x + cr * y) + cp * z,
  ];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  // The scene's logical camera keeps the controls level. A second view
  // projects and culls source geometry in the original image coordinates.
  class LeveledView extends RectilinearView {
    #sourceView = new RectilinearView();

    #source() {
      // Marzipano's projection parameters rotate the world into the
      // camera. The vectors below describe the camera in the world.
      const yaw = this.yaw(), pitch = -this.pitch(), roll = -this.roll();
      const sy = Math.sin(yaw), cy = Math.cos(yaw);
      const st = Math.sin(pitch), ct = Math.cos(pitch);
      const sc = Math.sin(roll), cc = Math.cos(roll);
      const forward = rotate([sy * ct, st, cy * ct]);
      const right = rotate([cy * cc - sy * st * sc, ct * sc, -sy * cc - cy * st * sc]);
      const imageYaw = Math.atan2(forward[0], forward[2]);
      const imagePitch = Math.atan2(forward[1], Math.hypot(forward[0], forward[2]));
      const si = Math.sin(imageYaw), ci = Math.cos(imageYaw), ti = Math.sin(imagePitch);
      const imageRight = [ci, 0, -si];
      const imageUp = [-si * ti, Math.cos(imagePitch), -ci * ti];

      this.#sourceView.setSize(this.size());
      this.#sourceView.setParameters({
        yaw: imageYaw, pitch: -imagePitch,
        roll: -Math.atan2(dot(right, imageUp), dot(right, imageRight)),
        fov: this.fov(),
        projectionCenterX: this.projectionCenterX(),
        projectionCenterY: this.projectionCenterY(),
      });
      return this.#sourceView;
    }

    projection() {
      return this.#source().projection();
    }

    inverseProjection() {
      return this.#source().inverseProjection();
    }

    intersects(vertices) {
      return this.#source().intersects(vertices);
    }

    coordinatesToPerspectiveTransform(coords, radius, transforms) {
      return this.#source().coordinatesToPerspectiveTransform(coords, radius, transforms);
    }

    destroy() {
      this.#sourceView.destroy();
      super.destroy();
    }
  }

  return new LeveledView(parameters, limiter);
}
