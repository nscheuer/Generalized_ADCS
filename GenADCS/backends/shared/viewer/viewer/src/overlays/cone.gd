extends "res://src/overlays/overlay.gd"
## A sensor's field of view: a translucent cone (or pyramid for 2-axis sensors)
## anchored at the sensor's body position, colored by active status.

var mesh_node: MeshInstance3D
var _boresight := Vector3.BACK
var _pos := Vector3.ZERO
var _half := 0.1
var _half_y := -1.0
var _sensor_index := -1
var _active_color := Color(0.25, 0.9, 0.55, 0.25)
var _inactive_color := Color(0.95, 0.25, 0.25, 0.18)
var _mat: StandardMaterial3D


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	var bidirectional := false
	var sensors: Array = scene_desc.get("sensors", [])
	for i in sensors.size():
		var s: Dictionary = sensors[i]
		if s.get("id") == desc.get("sensor"):
			_sensor_index = i
			var b: Array = s.get("boresight_body", [0, 0, 1])
			_boresight = Vector3(b[0], b[1], b[2]).normalized()
			var p: Array = s.get("position_body_m", [0, 0, 0])
			_pos = Vector3(p[0], p[1], p[2])
			_half = float(s.get("fov_half_rad", 0.1))
			bidirectional = bool(s.get("bidirectional", false))
			if s.has("fov_half_y_rad"):
				_half_y = float(s["fov_half_y_rad"])
			break
	var op := float(desc.get("opacity", 0.25))
	_active_color = color_of(desc.get("color"), Color(0.3, 0.9, 0.6))
	_active_color.a = op
	_inactive_color = Color(0.95, 0.28, 0.25, op * 0.85)
	_mat = unshaded(_active_color, false, true)
	mesh_node = MeshInstance3D.new()
	mesh_node.mesh = unit_pyramid(minf(_half, deg_to_rad(89.0)), minf(_half_y, deg_to_rad(89.0))) if _half_y > 0.0 else unit_cone(minf(_half, deg_to_rad(89.0)))
	mesh_node.material_override = _mat
	mesh_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mesh_node.position = _pos
	add_child(mesh_node)
	if bidirectional:
		add_opposite(mesh_node)


## Share the sensor's position, scale, visibility and material, reversing local +Y.
static func add_opposite(front: MeshInstance3D) -> void:
	var back := MeshInstance3D.new()
	back.mesh = front.mesh
	back.material_override = front.material_override
	back.cast_shadow = front.cast_shadow
	back.rotate_x(PI)
	front.add_child(back)


## Apex at the origin, axis +Y, slant height 1, open base.
static func unit_cone(half: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var n := 48
	var r := sin(half)
	var h := cos(half)
	for i in n:
		var a0 := TAU * i / n
		var a1 := TAU * (i + 1) / n
		st.add_vertex(Vector3.ZERO)
		st.add_vertex(Vector3(r * cos(a0), h, r * sin(a0)))
		st.add_vertex(Vector3(r * cos(a1), h, r * sin(a1)))
	return st.commit()


static func unit_pyramid(hx: float, hy: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var tx := tan(hx)
	var ty := tan(hy)
	var corners := [
		Vector3(tx, 1.0, ty).normalized(),
		Vector3(-tx, 1.0, ty).normalized(),
		Vector3(-tx, 1.0, -ty).normalized(),
		Vector3(tx, 1.0, -ty).normalized(),
	]
	for i in 4:
		st.add_vertex(Vector3.ZERO)
		st.add_vertex(corners[i])
		st.add_vertex(corners[(i + 1) % 4])
	return st.commit()


static func unit_cone_outline(half: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_LINES)
	var n := 32
	var r := sin(half)
	var h := cos(half)
	for i in n:
		var a0 := TAU * i / n
		var a1 := TAU * (i + 1) / n
		st.add_vertex(Vector3(r * cos(a0), h, r * sin(a0)))
		st.add_vertex(Vector3(r * cos(a1), h, r * sin(a1)))
	for k in 4:
		var a := TAU * k / 4.0
		st.add_vertex(Vector3.ZERO)
		st.add_vertex(Vector3(r * cos(a), h, r * sin(a)))
	return st.commit()


static func unit_pyramid_outline(hx: float, hy: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_LINES)
	var tx := tan(hx)
	var ty := tan(hy)
	var corners := [
		Vector3(tx, 1.0, ty).normalized(),
		Vector3(-tx, 1.0, ty).normalized(),
		Vector3(-tx, 1.0, -ty).normalized(),
		Vector3(tx, 1.0, -ty).normalized(),
	]
	for i in 4:
		st.add_vertex(Vector3.ZERO)
		st.add_vertex(corners[i])
		st.add_vertex(corners[i])
		st.add_vertex(corners[(i + 1) % 4])
	return st.commit()


func update(ctx: Dictionary) -> void:
	var px_per_m: float = ctx["focal"] / maxf(ctx["d_craft"], 1e-9)
	var length_m := float(desc.get("length_px", 140.0)) / px_per_m
	mesh_node.position = _pos
	mesh_node.basis = align_y(_boresight, length_m, length_m)
	var is_active := true
	var frame: Dictionary = ctx.get("frame", {})
	if _sensor_index >= 0 and frame.has("user_sensor_active"):
		var arr: PackedFloat64Array = frame["user_sensor_active"]
		if _sensor_index < arr.size() and not is_nan(arr[_sensor_index]):
			is_active = arr[_sensor_index] >= 0.5
	_mat.albedo_color = _active_color if is_active else _inactive_color
	info = {"half_angle_rad": _half, "boresight_body": [_boresight.x, _boresight.y, _boresight.z], "active": is_active}
