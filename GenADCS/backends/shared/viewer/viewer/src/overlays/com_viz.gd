extends "res://src/overlays/overlay.gd"
## Center of mass marker (sphere + 3-axis crosshair) at com_body_m.

var _root: Node3D
var _com := Vector3.ZERO


func configure(descriptor: Dictionary, scene_desc: Dictionary) -> void:
	super.configure(descriptor, scene_desc)
	var sc: Dictionary = scene_desc.get("spacecraft", {})
	var c: Array = sc.get("com_body_m", [0.0, 0.0, 0.0])
	_com = Vector3(float(c[0]), float(c[1]), float(c[2]))

	_root = Node3D.new()
	_root.position = _com
	add_child(_root)

	var mat := unshaded(Color(1.0, 0.82, 0.15, 0.98), true, false)
	var sphere := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.28
	sm.height = 0.56
	sm.radial_segments = 16
	sm.rings = 8
	sphere.mesh = sm
	sphere.material_override = mat
	sphere.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_root.add_child(sphere)

	var arm_mat := unshaded(Color(1.0, 0.90, 0.35, 0.95), true, false)
	for axis in [Vector3(2.0, 0.08, 0.08), Vector3(0.08, 2.0, 0.08), Vector3(0.08, 0.08, 2.0)]:
		var bar := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = axis
		bar.mesh = bm
		bar.material_override = arm_mat
		bar.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_root.add_child(bar)


func update(ctx: Dictionary) -> void:
	var px_per_m: float = ctx["focal"] / maxf(ctx["d_craft"], 1e-9)
	var s := clampf(16.0 / px_per_m, 0.015, 0.35)
	_root.scale = Vector3.ONE * s
