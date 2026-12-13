extends "res://src/overlays/overlay.gd"
## Sensor location, FOV cone/pyramid, and 3-state visualization:
## - active (>= 0.5): filled class-colored cone + dot
## - inactive (-0.5 .. 0.5): outline cone + dot in class color
## - turned off (< -0.5): outline cone + dot in white

const Cone := preload("res://src/overlays/cone.gd")

const CLASS_COLORS := {
	"AutonomousStarTracker": Color(0.30, 0.78, 1.00),
	"CoarseSunSensor": Color(1.00, 0.85, 0.25),
	"CoarseSunSensorPair": Color(1.00, 0.85, 0.25),
	"FineSunSensor": Color(1.00, 0.60, 0.18),
	"FineEarthSensor": Color(0.20, 0.88, 0.48),
	"Magnetometer": Color(0.78, 0.48, 1.00),
	"Gyroscope": Color(1.00, 0.42, 0.62),
	"GNSS": Color(0.45, 0.95, 0.80),
	"Accelerometer": Color(0.65, 0.80, 1.00),
}

var _items: Array = []


static func _class_color(sensor_type: String) -> Color:
	return CLASS_COLORS.get(sensor_type, Color(0.75, 0.85, 0.95))


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	var target_id := String(descriptor.get("sensor", ""))
	var sensors: Array = scene_desc.get("sensors", [])
	for i in sensors.size():
		var s: Dictionary = sensors[i]
		var sid := String(s.get("id", "sensor%d" % i))
		if target_id != "" and sid != target_id:
			continue
		var stype := String(s.get("type", ""))
		var base_col := _class_color(stype)
		var p: Array = s.get("position_body_m", [0.0, 0.0, 0.0])
		var pos := Vector3(p[0], p[1], p[2])

		var marker_mat := unshaded(Color(base_col, 0.95), true, false)
		var marker := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 1.0
		sm.height = 2.0
		sm.radial_segments = 16
		sm.rings = 8
		marker.mesh = sm
		marker.material_override = marker_mat
		marker.position = pos
		marker.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(marker)

		var cone_node: MeshInstance3D = null
		var cone_mat: StandardMaterial3D = null
		var outline_node: MeshInstance3D = null
		var outline_mat: StandardMaterial3D = null
		var boresight := Vector3.BACK
		var has_fov := s.has("fov_half_rad")
		if has_fov:
			var b: Array = s.get("boresight_body", [0.0, 0.0, 1.0])
			boresight = Vector3(b[0], b[1], b[2]).normalized()
			var half := minf(float(s["fov_half_rad"]), deg_to_rad(89.0))
			var half_y := minf(float(s["fov_half_y_rad"]), deg_to_rad(89.0)) if s.has("fov_half_y_rad") else -1.0

			cone_mat = unshaded(Color(base_col, 0.25), false, true)
			cone_node = MeshInstance3D.new()
			cone_node.mesh = Cone.unit_pyramid(half, half_y) if half_y > 0.0 else Cone.unit_cone(half)
			cone_node.material_override = cone_mat
			cone_node.position = pos
			cone_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(cone_node)

			outline_mat = unshaded(Color(base_col, 0.85), false, true)
			outline_node = MeshInstance3D.new()
			outline_node.mesh = Cone.unit_pyramid_outline(half, half_y) if half_y > 0.0 else Cone.unit_cone_outline(half)
			outline_node.material_override = outline_mat
			outline_node.position = pos
			outline_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			outline_node.visible = false
			add_child(outline_node)
			if bool(s.get("bidirectional", false)):
				Cone.add_opposite(cone_node)
				Cone.add_opposite(outline_node)

		_items.append({
			"id": sid,
			"type": stype,
			"base_color": base_col,
			"index": i,
			"pos": pos,
			"boresight": boresight,
			"marker": marker,
			"marker_mat": marker_mat,
			"cone": cone_node,
			"cone_mat": cone_mat,
			"outline": outline_node,
			"outline_mat": outline_mat,
			"has_fov": has_fov,
			"enabled": bool(s.get("enabled", true)),
		})


func update(ctx: Dictionary) -> void:
	var px_per_m: float = ctx["focal"] / maxf(ctx["d_craft"], 1e-9)
	var marker_r := clampf(6.0 / px_per_m, 0.005, 0.25)
	var cone_len := float(desc.get("length_px", 120.0)) / px_per_m
	var frame: Dictionary = ctx.get("frame", {})
	var active_arr: PackedFloat64Array = frame.get("user_sensor_active", PackedFloat64Array())

	for item: Dictionary in _items:
		var idx: int = item["index"]
		var state := 1.0 if bool(item["enabled"]) else -1.0
		if idx < active_arr.size() and not is_nan(active_arr[idx]):
			state = active_arr[idx]

		var base_col: Color = item["base_color"]
		var is_off := state < -0.5
		var is_active := state >= 0.5

		var marker := item["marker"] as MeshInstance3D
		marker.scale = Vector3.ONE * (marker_r * (0.75 if is_off else 1.0))
		(item["marker_mat"] as StandardMaterial3D).albedo_color = (
			Color(1.0, 1.0, 1.0, 0.75) if is_off else Color(base_col, 0.95 if is_active else 0.65)
		)
		if item["has_fov"]:
			var b := align_y(item["boresight"] as Vector3, cone_len, cone_len)
			var cone := item["cone"] as MeshInstance3D
			var outline := item["outline"] as MeshInstance3D
			cone.basis = b
			outline.basis = b
			cone.visible = is_active
			outline.visible = not is_active
			(item["cone_mat"] as StandardMaterial3D).albedo_color = Color(base_col, 0.26)
			(item["outline_mat"] as StandardMaterial3D).albedo_color = (
				Color(1.0, 1.0, 1.0, 0.75) if is_off else Color(base_col, 0.85)
			)
