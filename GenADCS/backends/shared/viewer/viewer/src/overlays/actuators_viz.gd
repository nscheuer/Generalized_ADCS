extends "res://src/overlays/overlay.gd"
## Actuator positions and state visualization:
## - Reaction wheels: disc with alternating white and black quarters, spinning by speed.
## - Magnetorquers: bar that fills up/down along the dipole direction.
## - Thrusters: small nozzle marker with a procedural white gas plume when active.

var _wheels: Array = []    ## [{pivot, disc, axis, rw_index, angle}]
var _mtqs: Array = []      ## [{root, fill, fill_mat, axis, mtq_index, u_max}]
var _thrusters: Array = [] ## [{root, plume, axis, thruster_index, enabled_default}]
var _last_t := NAN


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	var disc_mesh := _quartered_disc_mesh(1.0, 0.25)
	var disc_mat := StandardMaterial3D.new()
	disc_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	disc_mat.vertex_color_use_as_albedo = true
	disc_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	disc_mat.no_depth_test = true
	disc_mat.render_priority = 10

	var filter_type := String(descriptor.get("actuator_type", ""))
	var rw_counter := 0
	var mtq_counter := 0
	var thr_counter := 0
	for a: Dictionary in scene_desc.get("actuators", []):
		var kind := String(a.get("type", ""))
		if filter_type != "" and kind != filter_type:
			continue
		var p: Array = a.get("position_body_m", [0.0, 0.0, 0.0])
		var ax: Array = a.get("axis_body", [0.0, 0.0, 1.0])
		var pos := Vector3(p[0], p[1], p[2])
		var axis := Vector3(ax[0], ax[1], ax[2]).normalized()

		if kind == "rw":
			var rw_idx := int(a.get("rw_index", rw_counter))
			rw_counter += 1
			var pivot := Node3D.new()
			pivot.position = pos
			pivot.basis = align_y(axis, 1.0, 1.0)
			add_child(pivot)

			var disc := MeshInstance3D.new()
			disc.mesh = disc_mesh
			disc.material_override = disc_mat
			disc.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			pivot.add_child(disc)

			_wheels.append({
				"pivot": pivot,
				"disc": disc,
				"axis": axis,
				"rw_index": rw_idx,
				"angle": 0.0,
			})
		elif kind == "mtq":
			var mtq_idx := int(a.get("mtq_index", mtq_counter))
			mtq_counter += 1
			var root := Node3D.new()
			root.position = pos
			root.basis = align_y(axis, 1.0, 1.0)
			add_child(root)

			var frame_mesh := BoxMesh.new()
			frame_mesh.size = Vector3(0.18, 1.0, 0.18)
			var frame_mat := unshaded(Color(0.85, 0.85, 0.9, 0.22), true, true)
			var frame_node := MeshInstance3D.new()
			frame_node.mesh = frame_mesh
			frame_node.material_override = frame_mat
			frame_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			root.add_child(frame_node)

			var fill_mesh := BoxMesh.new()
			fill_mesh.size = Vector3(0.14, 1.0, 0.14)
			var fill_mat := unshaded(Color(0.25, 0.85, 1.0, 0.9), true, false)
			var fill_node := MeshInstance3D.new()
			fill_node.mesh = fill_mesh
			fill_node.material_override = fill_mat
			fill_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			root.add_child(fill_node)

			_mtqs.append({
				"root": root,
				"fill": fill_node,
				"fill_mat": fill_mat,
				"axis": axis,
				"mtq_index": mtq_idx,
				"u_max": maxf(float(a.get("u_max", 1.0)), 1e-12),
			})
		elif kind == "thruster":
			var thr_idx := int(a.get("thruster_index", thr_counter))
			thr_counter += 1
			var root := Node3D.new()
			root.position = pos
			root.basis = align_y(-axis, 1.0, 1.0)
			add_child(root)

			# Small translucent nozzle bell (always shown for thruster mount & exhaust direction)
			var nozzle_mat := unshaded(Color(0.85, 0.85, 0.9, 0.35), true, false)
			var nozzle := MeshInstance3D.new()
			var nozzle_mesh := CylinderMesh.new()
			nozzle_mesh.top_radius = 0.06
			nozzle_mesh.bottom_radius = 0.03
			nozzle_mesh.height = 0.10
			nozzle_mesh.radial_segments = 12
			nozzle.mesh = nozzle_mesh
			nozzle.position = Vector3(0.0, 0.05, 0.0)
			nozzle.material_override = nozzle_mat
			nozzle.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			root.add_child(nozzle)

			# Procedural white gas plume (shown only when thruster is active)
			var plume_mat := ShaderMaterial.new()
			plume_mat.shader = preload("res://shaders/thruster_plume.gdshader")
			var plume := MeshInstance3D.new()
			var plume_mesh := CylinderMesh.new()
			plume_mesh.top_radius = 0.24
			plume_mesh.bottom_radius = 0.035
			plume_mesh.height = 1.0
			plume_mesh.radial_segments = 16
			plume_mesh.rings = 4
			plume_mesh.cap_top = false
			plume_mesh.cap_bottom = false
			plume.mesh = plume_mesh
			plume.position = Vector3(0.0, 0.58, 0.0)
			plume.material_override = plume_mat
			plume.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			plume.visible = bool(a.get("enabled", false))
			root.add_child(plume)

			_thrusters.append({
				"root": root,
				"plume": plume,
				"axis": axis,
				"thruster_index": thr_idx,
				"enabled_default": bool(a.get("enabled", false)),
			})


## Disc in XZ plane (axis +Y) with 4 alternating white and black quarters.
static func _quartered_disc_mesh(radius: float, height: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var half_h := 0.5 * height
	var segs_per_q := 12
	for q in 4:
		var col := Color.WHITE if (q % 2 == 0) else Color(0.08, 0.08, 0.10)
		var a_start := q * (PI * 0.5)
		for s in segs_per_q:
			var a0 := a_start + (PI * 0.5) * float(s) / float(segs_per_q)
			var a1 := a_start + (PI * 0.5) * float(s + 1) / float(segs_per_q)
			var p0_top := Vector3(radius * cos(a0), half_h, radius * sin(a0))
			var p1_top := Vector3(radius * cos(a1), half_h, radius * sin(a1))
			var p0_bot := Vector3(radius * cos(a0), -half_h, radius * sin(a0))
			var p1_bot := Vector3(radius * cos(a1), -half_h, radius * sin(a1))

			# Top face
			st.set_color(col)
			st.add_vertex(Vector3(0.0, half_h, 0.0))
			st.set_color(col)
			st.add_vertex(p0_top)
			st.set_color(col)
			st.add_vertex(p1_top)

			# Bottom face
			st.set_color(col)
			st.add_vertex(Vector3(0.0, -half_h, 0.0))
			st.set_color(col)
			st.add_vertex(p1_bot)
			st.set_color(col)
			st.add_vertex(p0_bot)

			# Rim
			st.set_color(col)
			st.add_vertex(p0_top)
			st.set_color(col)
			st.add_vertex(p0_bot)
			st.set_color(col)
			st.add_vertex(p1_top)

			st.set_color(col)
			st.add_vertex(p1_top)
			st.set_color(col)
			st.add_vertex(p0_bot)
			st.set_color(col)
			st.add_vertex(p1_bot)
	return st.commit()


func update(ctx: Dictionary) -> void:
	var px_per_m: float = ctx["focal"] / maxf(ctx["d_craft"], 1e-9)
	var rw_scale := clampf(16.0 / px_per_m, 0.015, 0.35)
	var mtq_len := clampf(38.0 / px_per_m, 0.03, 0.8)

	var frame: Dictionary = ctx.get("frame", {})
	var ts: float = float(frame.get("t", 0.0))
	var dt := 0.0 if is_nan(_last_t) else clampf(ts - _last_t, -1.0, 1.0)
	_last_t = ts

	var speeds: PackedFloat64Array = frame.get("wheel_speed", PackedFloat64Array())
	for w_entry: Dictionary in _wheels:
		var idx: int = w_entry["rw_index"]
		var omega := clampf(speeds[idx], -20.0, 20.0) if (idx < speeds.size() and not is_nan(speeds[idx])) else 0.0
		var angle := fmod(float(w_entry["angle"]) + omega * dt, TAU)
		w_entry["angle"] = angle
		var disc := w_entry["disc"] as MeshInstance3D
		disc.basis = Basis(Vector3.UP, angle).scaled(Vector3.ONE * rw_scale)

	var dipoles: PackedFloat64Array = frame.get("user_mtq_dipole", PackedFloat64Array())
	for m_entry: Dictionary in _mtqs:
		var idx: int = m_entry["mtq_index"]
		var raw := dipoles[idx] if (idx < dipoles.size() and not is_nan(dipoles[idx])) else 0.0
		var frac := clampf(raw / float(m_entry["u_max"]), -1.0, 1.0)
		var root := m_entry["root"] as Node3D
		root.basis = align_y(m_entry["axis"] as Vector3, mtq_len, mtq_len)
		var fill := m_entry["fill"] as MeshInstance3D
		var fill_h := maxf(absf(frac) * 0.5, 0.01)
		fill.scale = Vector3(1.0, fill_h, 1.0)
		fill.position = Vector3(0.0, 0.25 * frac if absf(frac) > 0.02 else 0.0, 0.0)
		(m_entry["fill_mat"] as StandardMaterial3D).albedo_color = (
			Color(0.2, 0.85, 1.0, 0.92) if frac >= 0.0 else Color(1.0, 0.45, 0.2, 0.92)
		)

	var thr_scale := clampf(42.0 / px_per_m, 0.04, 0.9)
	var thr_active: PackedFloat64Array = frame.get("user_thruster_active", PackedFloat64Array())
	for t_entry: Dictionary in _thrusters:
		var idx: int = t_entry["thruster_index"]
		var is_on := bool(t_entry["enabled_default"])
		if idx < thr_active.size() and not is_nan(thr_active[idx]):
			is_on = thr_active[idx] > 0.5
		var root := t_entry["root"] as Node3D
		root.basis = align_y(-(t_entry["axis"] as Vector3), thr_scale, thr_scale)
		(t_entry["plume"] as Node3D).visible = is_on
